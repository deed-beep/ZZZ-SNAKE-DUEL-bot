"""Causal GPU recognition, filtered tracking, GPU policy and controller dispatch."""

from collections import deque
from dataclasses import dataclass
import json
import time

import numpy as np
import torch

from decision_model import HISTORY_MS, ROUTES
from motion_feedback import ActionMotionFilter, SentAction
from predict import DELIVERY, GridRecognizer
from temporal import TemporalGridCorrector


POLICY_MODEL = DELIVERY / 'GPU决策闭环' / 'decision_gpu.torchscript.pt'
ROUTE_ARRAY = np.array(ROUTES, dtype=np.int8)
VECTORS = ((0, -1), (1, 0), (0, 1), (-1, 0))


@dataclass(frozen=True)
class Decision:
    direction: int
    boost: bool
    confidence: float
    plan: tuple
    safety_override: bool


def immediate_clear(board, x, y, heading):
    clear = np.zeros(4, dtype=bool)
    for k, (dx, dy) in enumerate(VECTORS):
        nx, ny = x + dx, y + dy
        if 0 <= nx < 29 and 0 <= ny < 25 and (k - (heading-1)) % 4 != 2:
            cell = board[ny, nx]
            clear[k] = cell == 0 or 12 <= cell <= 15
    return clear


def choose_action(scores, board, head, previous, boost_state, boost_mode, straight_bias=.40, repeat_bias=.26, safety=True):
    routes = scores[:36].copy()
    first = ROUTE_ARRAY[:, 0]
    routes += (first == head.state_id-1) * straight_bias
    if previous is not None:
        routes += (first == previous-1) * repeat_bias
    routes[(first - (head.state_id-1)) % 4 == 2] = -np.inf
    before = int(routes.argmax())
    if safety:
        clear = immediate_clear(board, head.x, head.y, head.state_id)
        if clear.any():
            routes[~clear[first]] = -np.inf
    picked = int(routes.argmax())
    eligible = [float(routes[first == k].max()) for k in range(4)]
    strength = np.exp(np.array(eligible) - max(eligible))
    confidence = float(strength[int(first[picked])] / strength.sum())

    if boost_mode == 'auto':
        a_score = scores[36:] - scores[36:].max()
        probability = np.exp(a_score)
        held = float(probability[2:].sum() / probability.sum())
        boost = boost_state if .38 < held < .62 else held >= .62
    else:
        boost = boost_mode == 'hold'
    plan = tuple(map(int, ROUTE_ARRAY[picked] + 1))
    return Decision(plan[0], bool(boost), confidence, plan, int(first[before]) != int(first[picked]))


class DecisionPolicy:
    def __init__(self, model_path=POLICY_MODEL, device='cuda', boost_mode='hold'):
        if boost_mode not in ('hold', 'off', 'auto'):
            raise ValueError('A 键模式必须是 hold、off 或 auto。')
        self.device = torch.device(device)
        with open(model_path, 'rb') as stream:
            self.model = torch.jit.load(stream, map_location=self.device).eval()
        config = POLICY_MODEL.parent / '运行参数.json'
        values = json.loads(config.read_text('utf8')) if config.is_file() else {}
        self.boost_mode = boost_mode
        self.straight_bias = float(values.get('straight_bias', .40))
        self.repeat_bias = float(values.get('repeat_bias', .26))
        self.history = deque(maxlen=32)

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def scores(self, board, head, timestamp_ms, boost_held):
        dt = timestamp_ms - self.history[-1][0] if self.history else 16.7
        if dt <= 0 or dt > 150:
            self.reset()
            dt = 16.7
        self.history.append((timestamp_ms, board.copy(), (head.x, head.y, head.state_id)))
        checks = [next((row for row in reversed(self.history) if row[0] <= timestamp_ms - horizon + .001), self.history[0])
                  for horizon in HISTORY_MS]
        boards = torch.from_numpy(np.stack([row[1] for row in checks])[None]).to(self.device)
        heads = torch.tensor([[row[2] for row in checks]], dtype=torch.int16, device=self.device)
        controls = torch.tensor([[float(boost_held), float(head.observed), min(dt/16.7, 3.)]], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type=='cuda'):
            output = self.model(boards, heads, controls)
        return output[0].float().cpu().numpy()

    def decide(self, board, head, timestamp_ms, sent=None):
        boost = sent.boost if sent else self.boost_mode != 'off'
        scores = self.scores(board, head, timestamp_ms, boost)
        return choose_action(scores, board, head, sent.direction if sent else None, boost,
                             self.boost_mode, self.straight_bias, self.repeat_bias)


class GridControlLoop:
    """Step the same three layers in offline replay or in a live match."""

    def __init__(self, policy, recognizer=None, feedback=True):
        self.policy = policy
        self.initial = recognizer
        self.corrector = TemporalGridCorrector(motion_filter=ActionMotionFilter() if feedback else None)
        self.last_timestamp = None
        self.sent = None

    def reset(self):
        self.corrector.reset()
        if hasattr(self.initial, 'reset_stream'):
            self.initial.reset_stream()
        self.policy.reset()
        self.last_timestamp = None
        self.sent = None

    def frame(self, rgb, timestamp_ms, send, *, red_alive=None, require_observed=False):
        if self.initial is None:
            raise RuntimeError('图像回路缺少识别模型。')
        if hasattr(self.initial, 'stream_logits'):
            if self.last_timestamp is not None:
                if timestamp_ms <= self.last_timestamp:
                    return None
                if timestamp_ms - self.last_timestamp > 150:
                    send(None, timestamp_ms)
                    self.reset()
            logits = self.initial.stream_logits(rgb, timestamp_ms)
        else:
            logits = self.initial.logits_rgb(rgb).float().cpu().numpy()
        return self.step(logits, timestamp_ms, send, red_alive=red_alive, require_observed=require_observed)

    def step(self, logits, timestamp_ms, send, *, red_alive=None, require_observed=False):
        if self.last_timestamp is not None and timestamp_ms <= self.last_timestamp:
            return None
        if self.last_timestamp is not None and timestamp_ms - self.last_timestamp > 150:
            send(None, timestamp_ms)
            self.reset()
        self.last_timestamp = timestamp_ms
        if getattr(self.initial,'direct',False) and getattr(self.initial,'telemetry',None):
            from red_head import HeadEstimate
            x,y,d,confidence=self.initial.telemetry['candidates'][0]
            self.policy.direct_confidence=confidence
            visual=HeadEstimate(x,y,d,confidence>=.17)
            board=self.corrector.update(logits,timestamp_ms,red_alive=red_alive,visual_head=visual)
        else:
            board = self.corrector.update(logits, timestamp_ms, red_alive=red_alive)
        head = self.corrector.red_head
        if head is None and red_alive is not False and not require_observed:
            predict = getattr(self.policy,'predict_missing_head',None)
            if predict is not None:
                head = predict(timestamp_ms)
        if head is None:
            send(None, timestamp_ms)
            self.policy.reset()
            self.sent = None
            return board, None, None
        refine = getattr(self.policy,'refine_head',None)
        if getattr(self.policy,'alignment',None)=='fused':
            self.policy.cnn_sample=getattr(self.initial,'telemetry',None)
        if refine is not None:
            head = refine(head,timestamp_ms)
        if require_observed and not head.observed:
            send(None,timestamp_ms)
            self.sent=None
            return board,head,None
        decision = self.policy.decide(board, head, timestamp_ms, self.sent)
        receipt = send(decision, timestamp_ms)
        if receipt is not None:
            self.corrector.record_action(receipt)
            self.sent = receipt
        return board, head, decision


class DirectPad:
    """One update publishes direction and A together without a timed input hold."""

    def __init__(self, backend, button_a, clock=None):
        self.backend = backend
        self.button_a = button_a
        self.clock = clock or (lambda capture_ms: time.perf_counter()*1000.)
        self.last = None

    def __call__(self, decision, timestamp_ms):
        if decision is None:
            if self.last is not None:
                self.backend.reset()
                self.backend.update()
                self.last = None
            return None
        new = decision.direction, decision.boost
        if new == self.last:
            return None
        dx, dy = VECTORS[decision.direction-1]
        self.backend.left_joystick(x_value=32767*dx, y_value=-32767*dy)
        if decision.boost:
            self.backend.press_button(button=self.button_a)
        else:
            self.backend.release_button(button=self.button_a)
        self.backend.update()
        self.last = new
        return SentAction(decision.direction, decision.boost, self.clock(timestamp_ms), decision.confidence)

    def hold_boost_without_steering(self):
        if self.last != (None, True):
            self.backend.left_joystick(x_value=0, y_value=0)
            self.backend.press_button(button=self.button_a)
            self.backend.update()
            self.last = (None, True)
