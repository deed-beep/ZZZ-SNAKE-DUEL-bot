"""Shared recurrent action values from directional reachability on a 29x25 board."""
from pathlib import Path

import torch
from torch import nn

from board_route_search import ALL, BITS, COLS, LEFT, RIGHT, LEGAL, NEXT, popcount, ADJ

WEIGHTS = Path(__file__).parent / '交付' / 'GPU决策闭环' / 'global_cfc.pt'
WIDTH = 32
FEATURES = 16


def encode(scene, root, heading, blocked, speed, observed, previous_a, resource_paths=None):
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
        if resource_paths is not None:
            # Preserve the 30-step network features. Extend only the missing
            # distances for the exact comparison on this static board.
            paths=[round(6/v-5) if v else None for v in distances[:2]]
            if safe and wave and step==30:
                pending=[i for i in (0,1) if paths[i] is None and targets[i] & ~(solid|incoming)]
                depth=31
                while pending and wave:
                    for i in pending[:]:
                        if targets[i] & wave:
                            paths[i]=depth
                            pending.remove(i)
                    wave=(((wave & ~LEFT)>>1)|((wave & ~RIGHT)<<1)|(wave>>COLS)|((wave<<COLS)&ALL)) & ~(visited|solid|incoming)
                    visited |= wave
                    depth+=1
            resource_paths.append(paths if safe else [None,None])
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


def diamond_routes(rows,paths):
    """Compare shortest safe routes from the projected turn, in cells."""
    choices=[i for i,r in enumerate(rows) if r[1] and not r[12] and r[6]>0]
    bean=min((paths[i][0] for i in choices if paths[i][0]),default=None)
    gem=min((paths[i][1] for i in choices if paths[i][1]),default=None)
    prefer=bean is not None and gem is not None and gem<4*bean
    routes=[i for i in choices if paths[i][1]==gem] if prefer else []
    return dict(bean=bean,diamond=gem,routes=routes)


def food_conflict(rows,paths,priority,chosen):
    """Only trade the nearest bean for a diamond, never a relief or exit route."""
    if not priority['routes'] or chosen in priority['routes']:
        return []
    if paths[chosen][0]!=priority['bean'] or rows[chosen][10]>=.999:
        return []
    # Restricted and contested lanes remain with the recurrent policy.
    return [i for i in priority['routes'] if rows[i][7]==0 and rows[i][3]>=.85
            and rows[i][4]>=min(.52,rows[chosen][4]) and rows[i][6]>=2/3
            and rows[i][5]>=.5]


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
