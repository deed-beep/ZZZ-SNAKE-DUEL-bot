"""Causal evidence fusion and board constraints for the 18-class CNN output."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, isfinite

import cv2
import numpy as np

from red_head import DIRECTIONS, RedHeadTracker


ROWS, COLS, CLASSES = 25, 29, 18
ENDPOINT_GROUPS = ((1, 5, 1), (5, 9, 3), (9, 10, 1), (10, 11, 3))


@dataclass(frozen=True)
class TemporalConfig:
    history: float = 0.12
    endpoints: float = 1.3
    spike_fill: float = 4.0
    spike_underbody: float = 3.0
    reset_gap_ms: float = 150.0
    body_links: float = 1.5
    red_tracking: bool = True
    red_memory: float = .68
    red_move: float = 1.2
    red_jump: float = 8.0


def shifted(padded, dy, dx):
    return padded[1 + dy:1 + dy + ROWS, 1 + dx:1 + dx + COLS]


@lru_cache(maxsize=1)
def spike_templates():
    # A radius-one circle can touch a different set of corner cells depending
    # on its subcell phase. The calibration uses circle/rectangle intersection.
    axis = np.arange(-1, 2, dtype=np.float32)
    masks = {}
    for fy in np.linspace(0.0, 1.0, 33, endpoint=False):
        dy = np.maximum(np.maximum(axis - fy, fy - (axis + 1)), 0.0)
        for fx in np.linspace(0.0, 1.0, 33, endpoint=False):
            dx = np.maximum(np.maximum(axis - fx, fx - (axis + 1)), 0.0)
            mask = dy[:, None] ** 2 + dx[None, :] ** 2 < 1.0
            masks[mask.tobytes()] = mask.astype(np.float32)
    return tuple((kernel, np.argwhere(kernel) - 1) for kernel in masks.values())


def fit_spikes(evidence, last_coverage, continuity):
    # Greedily fit separated centers. Each track needs present-frame evidence
    # at several cells even when a previous footprint supports the fit.
    if np.count_nonzero(evidence > 0) < 2:
        return np.zeros_like(evidence, dtype=bool)
    templates = spike_templates()
    capped = np.clip(evidence, -2.8, 4.0)
    if last_coverage is not None:
        capped += last_coverage * (0.65 * continuity)
    coverage = np.zeros_like(evidence, dtype=bool)
    centers = np.ones_like(coverage)
    for _ in range(3):
        fits = np.stack([cv2.filter2D(capped, -1, template, borderType=cv2.BORDER_CONSTANT)
                         for template, _ in templates])
        fits[:, ~centers] = -np.inf
        for kind, cells in enumerate(fits):
            for _ in range(4):
                r, c = np.unravel_index(cells.argmax(), cells.shape)
                if cells[r, c] < 5.0:
                    break
                ys, xs = (templates[kind][1] + (r, c)).T
                valid = (ys >= 0) & (ys < ROWS) & (xs >= 0) & (xs < COLS)
                ys, xs = ys[valid], xs[valid]
                support = evidence[ys, xs][~coverage[ys, xs]]
                if np.count_nonzero(support > 0) >= 2 and support.max(initial=0.0) > 1.0:
                    break
                cells[r, c] = -np.inf
            else:
                cells.fill(-np.inf)
        kind, r, c = np.unravel_index(fits.argmax(), fits.shape)
        if fits[kind, r, c] < 5.0:
            break
        ys, xs = (templates[kind][1] + (r, c)).T
        valid = (ys >= 0) & (ys < ROWS) & (xs >= 0) & (xs < COLS)
        ys, xs = ys[valid], xs[valid]
        coverage[ys, xs] = True
        capped[ys, xs] = np.minimum(capped[ys, xs], 0)
        centers[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = False
    return coverage


def cardinal_rules(scores, raw_states, prev_states, continuity, strength):
    snake = np.pad(((raw_states >= 1) & (raw_states <= 11)) | (raw_states == 17), 1)
    degree = sum(shifted(snake, dy, dx).astype(np.int8) for dy, dx in DIRECTIONS)
    scores[9:11] += strength * np.where(degree == 1, .55, np.where(degree == 0, -.72, -.2))
    if prev_states is not None:
        previous_red = np.pad((prev_states >= 1) & (prev_states <= 4), 1)
        previous_other = np.pad((prev_states >= 5) & (prev_states <= 8), 1)
        scores[9] += 0.4 * strength * continuity * (prev_states == 9)
        scores[10] += 0.4 * strength * continuity * (prev_states == 10)
    for k, (dy, dx) in enumerate(DIRECTIONS):
        rear = shifted(snake, -dy, -dx)
        aligned = strength * np.where(rear, .57, -.14)
        scores[1 + k] += aligned
        scores[5 + k] += aligned
        if prev_states is not None:
            # The head can stay within a cell, advance along its facing, or
            # turn. A large current-frame margin can still re-anchor a track.
            for offset, former in ((1, previous_red), (5, previous_other)):
                straight = shifted(former, -dy, -dx)
                same = prev_states == offset + k
                scores[offset + k] += strength * continuity * (1.25 * straight + .83 * same)


def limit_endpoints(scores):
    # Removing one endpoint candidate can expose a different endpoint class.
    while True:
        winner = scores.argmax(axis=0).ravel()
        changed = False
        for start, stop, limit in ENDPOINT_GROUPS:
            active = np.flatnonzero((winner >= start) & (winner < stop))
            if len(active) <= limit:
                continue
            ys, xs = np.unravel_index(active, (ROWS, COLS))
            best = scores[winner[active], ys, xs]
            alternatives = np.maximum(scores[:start, ys, xs].max(axis=0), scores[stop:, ys, xs].max(axis=0))
            order = np.argsort(-(best - alternatives), kind='stable')[limit:]
            scores[start:stop, ys[order], xs[order]] = -np.inf
            changed = True
        if not changed:
            return


def fill_body_links(scores, raw_states, previous, strength):
    # A one-cell hole between snake segments is more plausible as body when
    # the same cell carried a segment in recent observations.
    snake = np.pad(((raw_states >= 1) & (raw_states <= 11)) | (raw_states == 17), 1)
    north, east, south, west = (shifted(snake, dy, dx) for dy, dx in DIRECTIONS)
    aligned = (north & south) | (east & west)
    recent_body = np.maximum(previous[11], previous[17]) >= -1.5
    scores[11] += strength * (aligned & recent_body)


class TemporalGridCorrector:
    """Per-match state. update() returns a uint8 [25, 29] corrected grid."""

    def __init__(self, config=None, motion_filter=None):
        self.config = config if config is not None else TemporalConfig()
        self.motion_filter = motion_filter
        self.red_tracker = (RedHeadTracker(self.config.red_memory, self.config.red_move, self.config.red_jump)
                            if self.config.red_tracking else None)
        self.reset()

    def reset(self):
        self.last_time = None
        self.history = None
        self.states = None
        self.coverage = None
        self.red_head = None
        if self.red_tracker is not None:
            self.red_tracker.reset()
        if self.motion_filter is not None:
            self.motion_filter.reset()

    def record_action(self, action):
        if self.motion_filter is not None:
            self.motion_filter.sent(action)

    def update(self, prediction, timestamp_ms, *, red_alive=None, visual_head=None):
        time = float(timestamp_ms)
        if not isfinite(time):
            raise ValueError('时间戳必须是有限的毫秒数。')
        if red_alive is not None and not isinstance(red_alive, (bool, np.bool_)):
            raise ValueError('red_alive 须为 True、False 或 None。')
        array = np.asarray(prediction)
        if array.shape == (ROWS, COLS) and array.dtype.kind in 'iu':
            if array.min() < 0 or array.max() >= CLASSES:
                raise ValueError('状态编号必须在 0–17。')
            logits = np.full((CLASSES, ROWS, COLS), -3.0, dtype=np.float32)
            np.put_along_axis(logits, array[None], 0.0, axis=0)
        elif array.shape == (CLASSES, ROWS, COLS) and array.dtype.kind == 'f' and np.isfinite(array).all():
            logits = array.astype(np.float32, copy=False)
        else:
            raise ValueError('需要 [18,25,29] 有限浮点分数或 [25,29] 整数状态。')

        dt = time - self.last_time if self.last_time is not None else 0.0
        if dt <= 0 or dt > self.config.reset_gap_ms:
            self.reset()
        continuity = exp(-max(0.0, dt - 16.0) / 52.0) if self.history is not None else 0.0
        raw_states = logits.argmax(axis=0)
        evidence = np.clip(logits - logits.max(axis=0), -7.0, 0.0)
        corrected = logits.copy()

        if self.history is not None and self.config.history:
            prior = self.config.history * continuity * self.history
            corrected[0] += prior[0]
            corrected[9:12] += prior[9:12]
            corrected[16:18] += prior[16:18]
            # Any rising serpent evidence cancels retention of collectible items.
            item_visible = (raw_states == 0) | ((raw_states >= 12) & (raw_states <= 15))
            corrected[12:16] += np.where(item_visible, prior[12:16] * .72, prior[12:16] * 1.4)

        if self.config.endpoints:
            cardinal_rules(corrected, raw_states, self.states, continuity, self.config.endpoints)

        if self.config.body_links and self.history is not None:
            fill_body_links(corrected, raw_states, self.history, self.config.body_links * continuity)

        coverage = None
        if self.config.spike_fill:
            spike_evidence = logits[16:18].max(axis=0) - logits[:16].max(axis=0)
            coverage = fit_spikes(spike_evidence, self.coverage, continuity)
            corrected[16:18] += self.config.spike_fill * coverage
            if self.config.spike_underbody and self.history is not None:
                last_body = np.maximum(self.history[11], self.history[17]) >= -1.3
                corrected[17] += self.config.spike_underbody * continuity * (coverage & last_body)

        if self.red_tracker is not None:
            preliminary = corrected.argmax(axis=0)
            motion_prior = self.motion_filter.prior(time) if self.motion_filter is not None else None
            if visual_head is not None and red_alive is not False:
                self.red_head=visual_head
            else:
                self.red_head = self.red_tracker.update(logits, preliminary, time, red_alive, motion_prior=motion_prior)
            if self.motion_filter is not None:
                if red_alive is not None and not red_alive:
                    self.motion_filter.reset()
                else:
                    self.motion_filter.observe(self.red_head, time)
            corrected[1:5] = -np.inf
            if self.red_head is not None:
                head = self.red_head
                y, x = head.y, head.x
                raw_spike_margin = logits[16:18, y, x].max() - logits[:16, y, x].max()
                if preliminary[y, x] >= 16 or raw_spike_margin >= 1.0:
                    spike_state = 16 + corrected[16:18, y, x].argmax()
                    corrected[spike_state, y, x] = np.inf
                else:
                    corrected[head.state_id, y, x] = np.inf

        if self.config.endpoints:
            limit_endpoints(corrected)
        output = corrected.argmax(axis=0).astype(np.uint8)
        if self.history is None:
            self.history = evidence
        else:
            memory = .46 * continuity
            self.history = memory * self.history + (1.0 - memory) * evidence
        self.states = output.copy()
        self.coverage = coverage
        self.last_time = time
        return output
