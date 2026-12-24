import torch
from torch import nn


class GatingNetwork(nn.Module):
    """State-dependent expert weights. Starts as an equal blend."""

    def __init__(self, input_dim, n_experts, hidden_dim=64):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.logits = nn.Linear(hidden_dim, n_experts)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, features):
        return torch.softmax(self.logits(self.hidden(features)), dim=-1)
