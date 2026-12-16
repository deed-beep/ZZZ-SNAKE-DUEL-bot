"""Closed-loop global CfC policy. The inherited code supplies vision and motion tracking."""
from collections import Counter
from dataclasses import replace
from math import floor
from time import perf_counter

import torch

from board_route_search import BITS, LEGAL, NEXT, DIRS, xy, gap
from decision_control import Decision
from explicit_decision import ExplicitPolicy, Turn, pixels_to_corner
from global_cfc import GlobalCfC, WEIGHTS, WIDTH, encode


class GlobalPolicy(ExplicitPolicy):
    def __init__(self, variant):
        self.variant = variant
        self.alignment = "original"
        self.stats = Counter()
        self.net = GlobalCfC().eval()
        weights = WEIGHTS.with_name('global_cfc_v3.pt') if variant in ('v3','v5') else WEIGHTS
        self.net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        super().__init__(global_targets=True, native_targets=True, rival_race=True)
        self.boost_mode = 'auto'

    def reset(self):
        super().reset()
        self.state = torch.zeros(1, 3, WIDTH)
        self.last_update = None
        self.last_heading = None
        self.telemetry = None
        self.last_good = None
        self.requested_a = True
        self.rearm_until = -1.
        self.slow_since = None

    def refine_head(self, head, stamp):
        refined = super().refine_head(head, stamp)
        if self.variant == 'v1':
            return refined
        if self.eye is not None:
            self.last_good = (stamp, refined)
        elif self.last_good:
            before, old = self.last_good
            age = stamp - before
            distance = abs(refined.x-old.x) + abs(refined.y-old.y)
            limit = 212 if self.variant == 'v5' else 150
            if 0 < age <= limit and distance > 1.25 + .019 * age:
                predicted = self.predict_missing_head(stamp)
                if predicted:
                    self.stats['jump_rejected'] += 1
                    return predicted
        return refined

    def predict_missing_head(self, stamp):
        estimate = super().predict_missing_head(stamp)
        if estimate or self.variant != 'v5' or not self.native_anchor:
            return estimate
        before, point, facing = self.native_anchor
        age = stamp - before
        if not 130 < age <= 212:
            return None
        # Bridge a short loss of the eye pair at the border. Keep the last
        # confirmed heading until the new lane is observed.
        travel = min(82., age * self.witness.speed / 1000)
        px = tuple(min(bound, max(16., p+travel*d)) for p,d,bound in zip(point,facing,(912,784)))
        self.recovery_eye = px
        return self.head_at(px, DIRS.index(facing))

    def warmup(self):
        self.stats.clear()
        self.pickups.clear()

    @torch.inference_mode()
    def decide(self, board, head, timestamp_ms, sent):
        stamp = timestamp_ms
        start = head.y * 29 + head.x
        heading = head.state_id - 1
        scene = self.update_scene(board, start, heading, head.observed, stamp)
        if self.variant != 'v1':
            # Keep the recent body trail when the recognizer drops an occupied cell.
            trail = set(list(self.trail)[1:4])
            scene = replace(scene, solid=scene.solid | sum(BITS[p] for p in trail
                            if p != start and gap(p,start) <= 3))
        speed = self.witness.speed
        eye = self.eye or self.recovery_eye
        lag = self.replay_lag if self.replay_lag is not None else max(0., min(.065, perf_counter()-stamp/1000))
        lead_px = speed * (lag + self.lead + .010)
        offset = pixels_to_corner(start, heading, eye) if eye else 16.
        margin = 16 if self.variant == 'v2' else 9
        if self.variant == 'v5':
            # The last two lanes by a wall show a one-cell early bias.
            wall = (head.y,28-head.x,24-head.y,head.x)[heading]
            margin = 1 if wall <= 4 else 4
        if self.alignment == 'timed':
            # v3 full: observed bends concentrated one cell before the requested lane.
            wall=(head.y,28-head.x,24-head.y,head.x)[heading]
            margin=0 if wall<=4 else 3
            if self.eye is None and self.recovery_eye is None:
                margin=4
        steps = max(0, min(3, floor((lead_px - offset + margin) / 32)))
        root, path, blocked = start, [start], 0
        for step in range(1, steps+1):
            ahead = NEXT[root][heading]
            if not scene.safe(ahead, step):
                break
            if self.variant != 'v1' and not any(
                    scene.safe(NEXT[ahead][d], step+1) and not blocked & BITS[NEXT[ahead][d]]
                    for d in LEGAL[heading]):
                self.stats['closed_front'] += 1
                break
            blocked |= BITS[root]
            path.append(ahead)
            root = ahead

        last_a = self.requested_a if self.variant in ('v3','v5') else (sent.boost if sent else True)
        raw = encode(scene, root, heading, blocked, speed, head.observed, last_a)
        dt = 25 if self.last_update is None else stamp-self.last_update
        if self.last_heading != heading or dt > 150 or dt <= 0:
            self.state.zero_()
        self.last_update, self.last_heading = stamp, heading
        scores, button, self.state = self.net(torch.tensor([raw]), self.state, min(6., max(0., dt/25)))
        self.requested_a = bool(button.item() >= 0)
        if self.variant in ('v3','v5'):
            if self.requested_a and speed < 225 and self.eye and len(self.witness.speeds) >= 3:
                if self.slow_since is None:
                    self.slow_since = stamp
                elif stamp - self.slow_since >= 400 and stamp - self.rearm_until > 1700:
                    self.rearm_until = stamp + 85
                    self.stats['speed_rearm'] += 1
                    self.slow_since = None
            elif speed >= 225 or not self.requested_a:
                self.slow_since = None
        boost = self.requested_a and stamp >= self.rearm_until
        logits = scores[0].tolist()
        moves = LEGAL[heading]
        legal = [i for i, row in enumerate(raw) if row[1]]
        if not legal:
            legal = [i for i, row in enumerate(raw) if row[0]]
        best = max(range(3), key=logits.__getitem__)
        chosen = max(legal, key=logits.__getitem__) if legal else 0
        action = moves[chosen]
        source = 'lnn' if legal and best == chosen else 'mask' if legal else 'trapped'
        self.bend = None
        if self.variant != 'v1' and self.pending_calibration:
            old = self.pending_calibration
            if stamp-old.stamp > 260 or heading != old.action:
                self.pending_calibration = None
            elif self.eye:
                self.calibrate_bend(old, stamp, speed, learn=False)
                self.pending_calibration = None
        if self.pending:
            turn = self.pending
            if heading == turn.action:
                if self.variant != 'v1':
                    self.pending_calibration = turn
                if self.eye and turn.eye:
                    dx, dy = DIRS[heading]
                    if (self.eye[0]-turn.eye[0])*dx + (self.eye[1]-turn.eye[1])*dy >= 4:
                        self.calibrate_bend(turn, stamp, speed, learn=True)
                        self.pending_calibration = None
                        if self.variant != 'v1':
                            self.lead = min(.112, max(.087, self.lead))
                self.pending = None
            elif (heading == turn.source and stamp-turn.stamp <= 202
                  and (not eye or pixels_to_corner(turn.corner, heading, eye) >= -20)
                  and scene.safe(NEXT[turn.corner][turn.action])):
                source = 'pending'
                action = turn.action
                self.bend = xy(turn.corner)
            else:
                self.pending = None
                self.stats['cancelled'] += 1
        if source != 'pending' and action != heading:
            self.pending = Turn(heading, action, root, stamp, self.eye)
            self.bend = xy(root)
            self.stats['turns'] += 1
        self.stats[source] += 1
        self.stats['frames'] += 1
        self.stats['a_off'] += int(not boost)
        self.reason = 'global_' + source
        self.route = list(map(xy, path))
        if NEXT[root][action] >= 0:
            self.route.append(xy(NEXT[root][action]))
        self.telemetry = dict(source=source, raw_direction=moves[best]+1, scores=[round(v,3) for v in logits],
                              requested_a=self.requested_a, rearming=stamp < self.rearm_until,
                              a_logit=round(button.item(),3), root=xy(root), lead_ms=round(self.lead*1000,2),
                              speed=round(speed,2), features=raw, margin_px=margin, lag_ms=round(lag*1000,2),
                              projected_eye=self.recovery_eye if self.eye is None else None)
        return Decision(action+1, boost, float(scores[0].softmax(-1)[chosen]), (action+1,), source != 'lnn')
