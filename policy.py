"""One pilot for either side of Space Duel."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from game_engine import OBS_DIM, N_MOVES


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(OBS_DIM, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.move = nn.Linear(64, N_MOVES) # Categorical Distribution
        self.fire = nn.Linear(64, 1) # Firing Distribution
 
    def forward(self, x):
        h = self.body(x)
        move = Categorical(logits=self.move(h))
        fire = Bernoulli(logits=self.fire(h).squeeze(-1))
        return move, fire

    @torch.no_grad()
    def act(self, obs, can_fire):
        """Sample (move_id, fire) for one ship or a list of ships."""
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        move, fire = self(x)
        moves = move.sample()
        shots = fire.sample().bool() & torch.as_tensor(can_fire, dtype=torch.bool)
        if x.ndim == 1:
            return moves.item(), shots.item()
        return list(zip(moves.tolist(), shots.tolist()))
