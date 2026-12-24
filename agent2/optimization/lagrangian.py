"""Optional multiplier that prices ammo above a per-match budget."""

from __future__ import annotations


class AmmoBudget:
    """Dual ascent on E[rounds fired] <= budget, both as fractions of total ammo."""

    def __init__(self, budget: float, learning_rate: float, maximum: float, enabled: bool = False):
        self.budget, self.learning_rate, self.maximum = budget, learning_rate, maximum
        self.enabled = enabled
        self.multiplier = 0.0

    def update(self, spent: float) -> float:
        """Take one projected step from a completed episode's ammo consumption."""
        if self.enabled:
            step = self.learning_rate * (spent - self.budget)
            self.multiplier = min(self.maximum, max(0.0, self.multiplier + step))
        return self.multiplier
