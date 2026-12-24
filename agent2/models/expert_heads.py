"""Joint-action value heads. Rows are own actions, columns the opponent's."""

from __future__ import annotations

import torch
from torch import nn

from ..core.action_mask import N_ACTIONS

EXPERTS = ("defense", "offense", "strategy")
EMBED_DIM = 128


class ExpertHead(nn.Module):
    """Features -> embedding -> 18 x 18 payoff matrix.

    The matrix is a state value plus own-action, opponent-action and interaction
    terms, so one observed joint action also informs its row and column.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(input_dim, EMBED_DIM), nn.ReLU())
        self.value = nn.Linear(EMBED_DIM, 1)
        self.rows = nn.Linear(EMBED_DIM, N_ACTIONS)
        self.columns = nn.Linear(EMBED_DIM, N_ACTIONS)
        self.joint = nn.Linear(EMBED_DIM, N_ACTIONS * N_ACTIONS)
        for layer in (self.value, self.rows, self.columns, self.joint):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        embedding = self.embed(features)
        payoff = (
            self.value(embedding).unsqueeze(-1)
            + self.rows(embedding).unsqueeze(-1)
            + self.columns(embedding).unsqueeze(-2)
            + self.joint(embedding).unflatten(-1, (N_ACTIONS, N_ACTIONS))
        )
        return payoff, embedding


class ExpertHeads(nn.ModuleList):
    def __init__(self, input_dim):
        super().__init__(ExpertHead(input_dim) for _ in EXPERTS)

    def forward(self, features):
        """Return (..., expert, 18, 18) payoffs and concatenated embeddings."""
        payoffs, embeddings = zip(*(head(features) for head in self))
        return torch.stack(payoffs, dim=-3), torch.cat(embeddings, dim=-1)
