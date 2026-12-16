"""Causal position-and-direction tracking for the player snake."""

from collections import deque
from dataclasses import dataclass
from math import exp

import numpy as np


DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class HeadEstimate:
    x: int
    y: int
    state_id: int
    observed: bool


def tail_path_bonus(board):
    """Use a tail-connected endpoint to break weak cold-start ties."""
    tail = np.argwhere(board == 9)
    bonus = np.zeros((4, *board.shape), dtype=np.float32)
    if len(tail) != 1:
        return bonus
    height, width = board.shape
    occupied = ((board >= 1) & (board <= 11)) | (board == 17)
    start = tuple(map(int, tail[0]))
    queue = deque([(start[0], start[1], 0)])
    visited = {start}
    while queue:
        y, x, depth = queue.popleft()
        links = [(d, y + dy, x + dx) for d, (dy, dx) in enumerate(DIRECTIONS)
                 if 0 <= y + dy < height and 0 <= x + dx < width and occupied[y + dy, x + dx]]
        if len(links) == 1 and depth:
            direction = (links[0][0] + 2) % 4
            bonus[direction, y, x] = min(2.0, .55 + depth * .14)
        for _, ny, nx in links:
            if (ny, nx) not in visited:
                visited.add((ny, nx))
                queue.append((ny, nx, depth + 1))
    return bonus


class RedHeadTracker:
    def __init__(self, memory, move_penalty, jump_penalty):
        self.memory = memory
        self.move_penalty = move_penalty
        self.jump_penalty = jump_penalty
        self.reset()

    def reset(self):
        self.belief = None
        self.last_time = None
        self.last_life_evidence = None
        self.require_head_to_resume = False

    def step_scores(self, dt):
        prior = self.belief * self.memory ** (max(dt, 1.0) / 16.0)
        _, height, width = prior.shape
        # Staying in a cell almost always preserves the facing. On arrival
        # in a new cell the new facing agrees with the displacement.
        stand = np.maximum(prior, np.roll(prior, 1, axis=0) - 4.0)
        stand = np.maximum(stand, np.roll(prior, -1, axis=0) - 4.0)
        step_from = np.maximum(prior, np.roll(prior, 1, axis=0) - .35)
        step_from = np.maximum(step_from, np.roll(prior, -1, axis=0) - .35)
        padded = np.pad(step_from, ((0, 0), (2, 2), (2, 2)), constant_values=-np.inf)
        move_penalty = self.move_penalty * min(1.0, 16.0 / dt)
        possible = np.empty_like(prior)
        for d, (dy, dx) in enumerate(DIRECTIONS):
            origin = padded[d, 2 - dy:2 - dy + height, 2 - dx:2 - dx + width]
            possible[d] = np.maximum(stand[d], origin - move_penalty)
            if dt >= 42.0:
                further = padded[d, 2 - 2*dy:2 - 2*dy + height, 2 - 2*dx:2 - 2*dx + width]
                possible[d] = np.maximum(possible[d], further - move_penalty - 1.15)
        return np.maximum(possible, -self.jump_penalty)

    def update(self, logits, board, timestamp_ms, red_alive=None, motion_prior=None):
        if red_alive is not None and not red_alive:
            self.reset()
            self.require_head_to_resume = True
            return None

        head_scores = logits[1:5]
        alternatives = np.maximum(logits[0], logits[5:].max(axis=0))
        margin = head_scores - alternatives
        peak = float(margin.max())
        tail_margin = float((logits[9] - np.maximum(logits[:9].max(axis=0), logits[10:].max(axis=0))).max())
        direct_head = peak >= .30
        visible_tail = tail_margin >= .45 and peak >= -8.5
        life_evidence = direct_head or (visible_tail and not self.require_head_to_resume)
        if life_evidence or red_alive is not None:
            self.last_life_evidence = timestamp_ms
            self.require_head_to_resume = False
        if self.last_life_evidence is None:
            return None
        if timestamp_ms - self.last_life_evidence > 240.0:
            self.reset()
            self.require_head_to_resume = True
            return None

        height, width = board.shape
        snake = ((board >= 1) & (board <= 11)) | (board == 17)
        padded = np.pad(snake, 1)
        emission = np.clip(margin, -13.0, 11.0)
        for d, (dy, dx) in enumerate(DIRECTIONS):
            rear = padded[1 - dy:1 - dy + height, 1 - dx:1 - dx + width]
            emission[d] += np.where(rear, .55, -.18)
        if self.belief is None:
            combined = emission
            if peak < 1.5:
                combined += tail_path_bonus(board)
        else:
            dt = max(1.0, timestamp_ms - self.last_time)
            # A heavily obscured frame carries less positional evidence, so it
            # cannot pull the track far away from its last plausible trajectory.
            reliability = .52 + .48 * exp(min(0.0, peak + .8) / 5.0)
            combined = self.step_scores(dt) + reliability * emission
            if motion_prior is not None and peak < 2.5:
                combined += motion_prior * min(1., (2.5 - peak) / 2.5)
        direction, y, x = np.unravel_index(combined.argmax(), combined.shape)
        self.belief = np.clip(combined - combined.max(), -24.0, 0.0)
        self.last_time = timestamp_ms
        return HeadEstimate(int(x), int(y), int(direction + 1), bool(margin[direction, y, x] >= .30))
