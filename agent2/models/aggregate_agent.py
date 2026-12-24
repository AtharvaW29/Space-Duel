"""The full network and the policy object that plays with it."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from ..core.action_mask import decode_action, observed_masks
from ..core.state_encoder import GameSpec, StateEncoder
from ..optimization.primal_dual import solve_matrix_game
from .backbone import FEATURE_DIM, Backbone
from .expert_heads import EMBED_DIM, EXPERTS, ExpertHeads
from .gating_network import GatingNetwork

POLICIES = (*EXPERTS, "equal", "aggregate")


class NetworkOutput(NamedTuple):
    features: torch.Tensor    # (batch, time, FEATURE_DIM)
    embeddings: torch.Tensor  # (batch, time, experts * EMBED_DIM)
    payoffs: torch.Tensor     # (batch, time, experts, 18, 18)
    hidden: torch.Tensor


class AggregateNetwork(nn.Module):
    def __init__(self, scales=(1.0,) * len(EXPERTS)):
        super().__init__()
        self.backbone = Backbone()
        self.experts = ExpertHeads(FEATURE_DIM)
        self.gate = GatingNetwork(FEATURE_DIM + len(EXPERTS) * EMBED_DIM, len(EXPERTS))
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32).clone())

    def forward(self, numerical, grid, hidden=None) -> NetworkOutput:
        features, hidden = self.backbone(numerical, grid, hidden)
        payoffs, embeddings = self.experts(features)
        return NetworkOutput(features, embeddings, payoffs, hidden)

    def gate_weights(self, output: NetworkOutput) -> torch.Tensor:
        return self.gate(torch.cat((output.features, output.embeddings), dim=-1))

    def blend(self, payoffs, weights) -> torch.Tensor:
        """Weighted sum of the expert matrices after dividing by fixed scales."""
        return ((weights / self.scales)[..., None, None] * payoffs).sum(dim=-3)

    def policy_matrix(self, output: NetworkOutput, policy: str):
        """Return the matrix a named policy plays, and its gate weights if any."""
        if policy in EXPERTS:
            return output.payoffs[..., EXPERTS.index(policy), :, :], None
        if policy == "equal":
            weights = torch.full_like(output.features[..., :len(EXPERTS)], 1 / len(EXPERTS))
        elif policy == "aggregate":
            weights = self.gate_weights(output)
        else:
            raise ValueError(f"Unknown policy {policy!r}. Choose from {POLICIES}")
        return self.blend(output.payoffs, weights), weights


class AggregateAgent:
    """Plays one seat of one match at a time. Call reset() between matches."""

    name = "Aggregate Duel Agent"

    def __init__(self, network: AggregateNetwork, spec: GameSpec, policy: str = "aggregate",
                 seed: int | None = None, device: str | torch.device = "cpu",
                 diagnostics: bool = False):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}. Choose from {POLICIES}")
        self.device = torch.device(device)
        self.network = network.to(self.device).eval()
        self.policy = policy
        self.diagnostics = diagnostics
        self.fallbacks = 0
        self.last_inputs = self.last_solution = self.last_gate = None
        self.encoder = StateEncoder(spec)
        self._rng = np.random.default_rng(seed)
        self._hidden = None

    def reset(self) -> None:
        self.encoder.reset()
        self._hidden = None
        self.last_inputs = self.last_solution = self.last_gate = None

    @torch.inference_mode()
    def act(self, obs: dict) -> tuple[int, bool]:
        numerical, grid = self.last_inputs = self.encoder.encode(obs)
        output = self.network(
            torch.from_numpy(numerical).to(self.device)[None, None],
            torch.from_numpy(grid).to(self.device)[None, None],
            self._hidden,
        )
        self._hidden = output.hidden
        matrix, weights = self.network.policy_matrix(output, self.policy)
        self.last_gate = None if weights is None else weights[0, 0].cpu().numpy()
        solution = solve_matrix_game(
            matrix[0, 0].cpu().numpy(), *observed_masks(obs), diagnostics=self.diagnostics)
        self.last_solution = solution
        self.fallbacks += solution.fallback is not None
        return decode_action(self._rng.choice(len(solution.policy), p=solution.policy))
