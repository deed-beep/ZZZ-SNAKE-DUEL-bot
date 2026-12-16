"""Shared recurrent action values from directional reachability on a 29x25 board."""
from pathlib import Path

import torch
from torch import nn

from board_route_search import ALL, BITS, COLS, LEFT, RIGHT, LEGAL, NEXT, popcount, ADJ

WEIGHTS = Path(__file__).parent / '交付' / 'GPU决策闭环' / 'global_cfc.pt'
WIDTH = 32
FEATURES = 16


def encode(scene, root, heading, blocked, speed, observed, previous_a):
    solid = scene.solid | blocked | BITS[root]
    targets = [0, 0, 0]
    for cell, kind in scene.items.items():
        if 12 <= kind <= 14:
            targets[kind - 12] |= BITS[cell]
    incoming = sum(BITS[i] for i, eta in scene.arrival.items() if eta <= 3)
    rows = []
    for move in LEGAL[heading]:
        first = NEXT[root][move]
        valid = first >= 0 and not (solid & BITS[first])
        safe = valid and scene.safe(first)
        wave = BITS[first] if valid else 0
        visited = wave
        distances = [0., 0., 0.]
        near = 0
        for step in range(1, 31):
            if not wave:
                break
            for i, mask in enumerate(targets):
                if not distances[i] and mask & wave:
                    distances[i] = 6. / (5 + step)
            if step == 5:
                near = popcount(visited)
            if step >= 10 and all(distances):
                break
            wave = (((wave & ~LEFT) >> 1) | ((wave & ~RIGHT) << 1)
                    | (wave >> COLS) | ((wave << COLS) & ALL)) & ~(visited | solid | incoming)
            visited |= wave
        area = popcount(visited)
        runway = 0
        point = root
        reward_line = 0.
        for offset in range(1, 8):
            point = NEXT[point][move]
            if point < 0 or solid & BITS[point] or not scene.safe(point, offset):
                break
            runway += 1
            item = scene.items.get(point)
            if item in (12, 13, 14):
                reward_line += (1 if item == 12 else 2) / (offset + 1)
        rows.append([float(valid), float(safe), float(move == heading),
                     min(1., area / 45), min(1., (near or area) / 19),
                     min(1., runway / 4), popcount(ADJ[first] & ~solid) / 3 if valid else 0.,
                     max(0., 1 - scene.fringe.get(first, 99) / 5),
                     *distances, min(1., reward_line), float(scene.items.get(first) == 15),
                     min(1., speed / 550), float(observed), float(previous_a)])
    return rows


class GlobalCfC(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(FEATURES * 2 + WIDTH, WIDTH), nn.Tanh())
        self.branches = nn.Linear(WIDTH, 4 * WIDTH)
        self.readout = nn.Linear(WIDTH, 2)

    def forward(self, x, state, dt):
        summary = x.mean(dim=-2, keepdim=True).expand_as(x)
        z = self.backbone(torch.cat((x, summary, state), dim=-1))
        short, long, slope, bias = self.branches(z).chunk(4, dim=-1)
        gate = torch.sigmoid(slope * dt + bias)
        state = torch.lerp(short.tanh(), long.tanh(), gate)
        output = self.readout(state)
        return output[..., 0], output[..., 1].mean(dim=-1), state
