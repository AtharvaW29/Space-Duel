"""Shared features for all heads: CNN, MLP and GRU, concatenated."""

from __future__ import annotations

import torch
from torch import nn

from ..core.state_encoder import GRID_SHAPE, NUMERICAL_SIZE
from .cnn_encoder import CNNEncoder
from .gru_encoder import GRUEncoder
from .mlp_encoder import MLPEncoder

BRANCH_DIM = 64
FEATURE_DIM = 3 * BRANCH_DIM


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNEncoder(GRID_SHAPE[0], BRANCH_DIM, GRID_SHAPE[1:])
        self.mlp = MLPEncoder(NUMERICAL_SIZE, BRANCH_DIM)
        self.gru = GRUEncoder(NUMERICAL_SIZE, BRANCH_DIM)

    def forward(self, numerical, grid, hidden=None):
        """Encode (batch, time, ...) inputs. Return features and the final GRU state."""
        batch, time = numerical.shape[:2]
        spatial = self.cnn(grid.flatten(0, 1).float()).view(batch, time, -1)
        memory, hidden = self.gru(numerical, hidden)
        return torch.cat((spatial, self.mlp(numerical), memory), dim=-1), hidden
