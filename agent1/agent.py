"""Recurrent joint-action value network and Space Duel policy."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .solver import solve_minimax
from .utils import (
    ACTION_COUNT,
    GRID_SHAPE,
    NUMERICAL_SIZE,
    decode_action,
    encode_observation,
    history_window,
    legal_actions,
)


class DuelNetwork(nn.Module):
    """Predict the joint-action table and a scalar continuation value."""

    def __init__(self):
        super().__init__()
        self.numerical_encoder = nn.Sequential(
            nn.Linear(NUMERICAL_SIZE, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(GRID_SHAPE[0], 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.GELU(),
        )
        self.temporal_encoder = nn.GRU(NUMERICAL_SIZE, 64, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(3 * 64, 128), nn.GELU())
        self.q_head = nn.Linear(128, ACTION_COUNT * ACTION_COUNT)
        self.value_head = nn.Linear(128, 1)

    def forward(
        self,
        numerical: torch.Tensor,
        spatial: torch.Tensor,
        history: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode right-padded histories, with one or more valid rows per sample."""
        history_states, _ = self.temporal_encoder(history)
        batch_indices = torch.arange(history.size(0), device=history.device)
        history_features = history_states[batch_indices, lengths.to(history.device) - 1]
        features = self.fusion(torch.cat((
            self.numerical_encoder(numerical),
            self.spatial_encoder(spatial),
            history_features,
        ), dim=-1))
        q = self.q_head(features).reshape(-1, ACTION_COUNT, ACTION_COUNT)
        return q, self.value_head(features).squeeze(-1)


class DuelAgent:
    """Consume pilot observations and return (move_id, fire) actions."""

    def __init__(
        self,
        model: DuelNetwork,
        history_steps: int = 25,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ):
        if history_steps < 1:
            raise ValueError("history_steps must be at least 1")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.history_steps = history_steps
        self._history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> DuelAgent:
        """Load the model and its training-time history length."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = DuelNetwork()
        model.load_state_dict(payload["model_state_dict"])
        return cls(model, history_steps=payload["history_steps"], seed=seed, device=device)

    def reset(self) -> None:
        """Clear the history before a new round."""
        self._history.clear()

    @torch.inference_mode()
    def act(self, observation: dict) -> tuple[int, bool]:
        numerical, spatial = encode_observation(observation)
        self._history.append(numerical)
        history, length = history_window(list(self._history), self.history_steps)
        q, _ = self.model(
            torch.as_tensor(numerical[None], device=self.device),
            torch.as_tensor(spatial[None], device=self.device),
            torch.as_tensor(history[None, :length], device=self.device),
            torch.tensor([length], device=self.device),
        )
        own_ids = legal_actions(observation["agent"]["can_fire"])
        opponent_ids = legal_actions(observation["opponent"]["can_fire"])
        matrix = q[0].cpu().numpy()[np.ix_(own_ids, opponent_ids)]
        policy, _ = solve_minimax(matrix)
        return decode_action(int(self._rng.choice(own_ids, p=policy)))
