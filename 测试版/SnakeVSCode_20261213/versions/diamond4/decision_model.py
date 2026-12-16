"""Full-board and head-centered CNN with 36 direction sequences and four A states."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


HISTORY_MS = (65.0, 30.0, 0.0)
ROUTE_HORIZONS_MS = (0.0, 20.0, 42.0)
ROUTES = tuple(route for route in product(range(4), repeat=3)
               if all((after - before) % 4 != 2 for before, after in zip(route, route[1:])))


class DecisionCNN(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.token = nn.Embedding(19, 10)
        self.local = nn.Sequential(nn.Conv2d(33, width, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(width, 64, 3, stride=2, padding=1), nn.SiLU(),
                                   nn.Flatten(), nn.Linear(64 * 25, 96), nn.SiLU())
        self.world = nn.Sequential(nn.Conv2d(10, 24, 5, stride=2, padding=2), nn.SiLU(),
                                   nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                                   nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, 48), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(96 + 48 + 21, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.10))
        self.direction = nn.Linear(128, 12)
        self.acceleration = nn.Linear(128, 4)
        self.register_buffer('offset', torch.arange(-4, 5), persistent=False)

    def forward(self, boards, heads, controls):
        batch = boards.shape[0]
        center = heads[:, -1, :2].long()
        cols = center[:, 0, None] + self.offset[None, :]
        rows = center[:, 1, None] + self.offset[None, :]
        inside = (rows[:, :, None] >= 0) & (rows[:, :, None] < 25) & (cols[:, None, :] >= 0) & (cols[:, None, :] < 29)
        index = rows.clamp(0, 24)[:, :, None] * 29 + cols.clamp(0, 28)[:, None, :]
        local = boards.flatten(2).gather(2, index.reshape(batch, 1, 81).expand(-1, 3, -1)).reshape(batch, 3, 9, 9)
        local = torch.where(inside[:, None], local, 18).long()
        walkable = (local == 0) | ((local >= 12) & (local <= 15))
        embedded = torch.cat((self.token(local), walkable.unsqueeze(-1)), dim=-1)
        local_features = self.local(embedded.permute(0, 1, 4, 2, 3).reshape(batch, 33, 9, 9))
        global_features = self.world(self.token(boards[:, -1].long()).permute(0, 3, 1, 2))
        offset = ((heads[:, :-1, :2].float() - heads[:, -1:, :2].float()) / 3).clamp(-2, 2).flatten(1)
        locations = torch.stack((center[:, 0] / 28., center[:, 1] / 24.), dim=1)
        heading = F.one_hot((heads[:, :, 2].long() - 1).clamp(0, 3), 4).float().flatten(1)
        summary = torch.cat((offset, locations, heading, controls), dim=1)
        shared = self.mix(torch.cat((local_features, global_features, summary), dim=1))
        return self.direction(shared).reshape(batch, 3, 4), self.acceleration(shared)


class GPUDecision(nn.Module):
    """Exported order is 36 legal triples followed by off/off, off/on, on/off, on/on."""

    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn
        self.register_buffer('routes', torch.tensor(ROUTES, dtype=torch.long))

    def forward(self, boards, heads, controls):
        direction, acceleration = self.cnn(boards, heads, controls)
        legal = (self.routes[:, 0][None, :] - (heads[:, -1, 2].long() - 1)[:, None]).remainder(4) != 2
        route = direction[:, 0, self.routes[:, 0]] + .45 * direction[:, 1, self.routes[:, 1]] + .22 * direction[:, 2, self.routes[:, 2]]
        return torch.cat((route.masked_fill(~legal, -10000.0), acceleration), dim=1)
