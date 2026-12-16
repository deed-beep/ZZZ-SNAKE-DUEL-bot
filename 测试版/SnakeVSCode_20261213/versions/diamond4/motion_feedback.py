"""Bounded alpha-beta motion filter driven by visual measurements and sent controls."""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class SentAction:
    direction: int
    boost: bool
    timestamp_ms: float
    confidence: float


class ActionMotionFilter:
    def __init__(self, delay_ms=42., strength=1.0):
        self.nominal_delay = float(delay_ms)
        self.strength = float(strength)
        self.axes = np.array(((0, -1), (1, 0), (0, 1), (-1, 0)), dtype=np.float32)
        y, x = np.indices((25, 29), dtype=np.float32)
        self.grid = np.stack((x, y), axis=-1)
        self.reset()

    def reset(self):
        self.position = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.measured = None
        self.stamp = None
        self.heading = None
        self.pending_outlier = None
        self.commands = deque(maxlen=12)
        self.delay_ms = self.nominal_delay

    def sent(self, action):
        if action.direction not in (1, 2, 3, 4) or not isfinite(action.timestamp_ms) or not 0 <= action.confidence <= 1:
            raise ValueError('反馈需要有效方向、发送时间与置信度。')
        if self.commands and action.timestamp_ms < self.commands[-1].timestamp_ms:
            raise ValueError('控制反馈必须按发送时刻排序。')
        if not self.commands or (self.commands[-1].direction, self.commands[-1].boost) != (action.direction, action.boost):
            self.commands.append(action)

    def observe(self, head, ms):
        if head is None or not head.observed:
            return
        measurement = np.array((head.x, head.y), dtype=np.float32)
        if self.stamp is None or ms - self.stamp > 180:
            self.position = measurement.copy()
            self.velocity.fill(0.)
        elif ms > self.stamp:
            dt = (ms - self.stamp) / 1000.
            prediction = self.position + self.velocity * dt
            residual = measurement - prediction
            if np.linalg.norm(residual) > 2.25 + 12*dt:
                # One far-away detection can be a false head. Two spatially
                # coherent direct detections can move the continuous track.
                if self.pending_outlier is None or np.linalg.norm(measurement-self.pending_outlier) > 1.5:
                    self.pending_outlier = measurement
                    return
                self.position = measurement.copy()
                self.velocity.fill(0.)
            else:
                self.position = prediction + .64 * residual
                self.velocity = np.clip(self.velocity + .085 / max(dt, .016) * residual, -17., 17.)
                if head.state_id != self.heading:
                    axis = self.axes[head.state_id - 1]
                    self.velocity = axis * max(0., float(self.velocity @ axis))
        self.pending_outlier = None
        if self.heading is not None and head.state_id != self.heading:
            command = next((row for row in reversed(self.commands)
                            if row.direction == head.state_id and row.confidence >= .46
                            and 12. <= ms - row.timestamp_ms <= 125.), None)
            if command is not None:
                self.delay_ms = float(np.clip(.86*self.delay_ms + .14*(ms - command.timestamp_ms), 24., 95.))
        self.heading = head.state_id
        self.measured = measurement
        self.stamp = ms

    def prior(self, ms):
        if self.position is None or not 0 < ms - self.stamp <= 155 or self.strength <= 0:
            return None
        age = ms - self.stamp
        origin = self.position + self.velocity * min(age, 96.) / 1000.
        nearest = self.measured + np.clip(origin - self.measured, -1.4, 1.4)
        squared = np.square(self.grid - nearest).sum(axis=-1)
        position = -np.minimum(squared * .27, .85)
        prior = np.broadcast_to(position, (4, 25, 29)).copy()
        command = next((row for row in reversed(self.commands)
                        if self.delay_ms <= ms - row.timestamp_ms <= self.delay_ms + 82.), None)
        if command is not None and (command.direction - self.heading) % 4 != 2:
            local = (squared <= 2.8).astype(np.float32)
            push = .46 if command.boost else .36
            prior[command.direction - 1] += local * (push * command.confidence)
        return prior * (self.strength * max(0., 1. - age / 200.))
