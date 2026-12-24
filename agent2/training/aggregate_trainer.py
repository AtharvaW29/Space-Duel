"""Trains the gate on match results, with the experts frozen by default."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..config import AGGREGATE_REWARD
from ..models.expert_heads import EXPERTS
from ..optimization.bellman import bellman_targets
from .checkpoints import cpu_state, save_atomic
from .expert_trainer import StageTrainer


class AggregateTrainer(StageTrainer):
    stage, stage_id, policies = "aggregate", 2, ("aggregate",)

    def __init__(self, *args, fine_tune: bool = False, **kwargs):
        self.fine_tune = fine_tune
        super().__init__(*args, **kwargs)

    @property
    def games_per_policy(self):
        return self.config.aggregate_games

    def make_optimizer(self):
        shared = (self.network.backbone, self.network.experts)
        for module in shared:
            module.requires_grad_(self.fine_tune)
        groups = [{"params": list(self.network.gate.parameters()),
                   "lr": self.config.gate_learning_rate}]
        if self.fine_tune:
            groups.append({"params": [p for module in shared for p in module.parameters()],
                           "lr": self.config.fine_tune_learning_rate})
        return torch.optim.Adam(groups)

    def enlist_experts(self) -> None:
        """Start the league with the finished experts as frozen opponents."""
        path = save_atomic({"network": cpu_state(self.network)},
                           self.run_dir / "league" / "experts-final.pt")
        for name in EXPERTS:
            self.league.add_checkpoint(path, name, f"checkpoint/final-{name}")

    def loss(self, batch):
        numerical, grids = self.tensor(batch.numerical), self.tensor(batch.grids)
        with torch.set_grad_enabled(self.fine_tune):
            online = self.network(numerical, grids)
        with torch.no_grad():
            # Frozen experts are identical in both networks, so encode them once.
            slow = self.target(numerical, grids) if self.fine_tune else online
            future, _ = self.target.policy_matrix(slow, "aggregate")
        trained = np.nonzero(batch.train)
        terminal = batch.terminal[trained]
        live = tuple(axis[~terminal] for axis in trained)
        values = np.zeros(len(terminal))
        values[~terminal] = self.next_values(future[live[0], live[1] + 1], batch, live)
        rewards = batch.components[trained] @ AGGREGATE_REWARD.signed()
        targets = bellman_targets(rewards, terminal, values, self.config.aggregate_gamma)

        matrix, _ = self.network.policy_matrix(online, "aggregate")
        own, other = batch.actions[trained].T
        predicted = matrix[trained[0], trained[1], own, other]
        return F.huber_loss(predicted, self.tensor(targets.astype(np.float32)))
