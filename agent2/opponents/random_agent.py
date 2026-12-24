"""Random pilots with varied persistence, trigger rates and forward drift."""

from .base import MOVES, ScriptedPilot


class RandomPilot(ScriptedPilot):
    name = "random"

    def __init__(self, spec, seed=None, fire_rate=0.5, max_hold=1, forward_bias=0.0):
        self.fire_rate, self.max_hold = fire_rate, max_hold
        weights = 2.0 ** (forward_bias * MOVES[:, 0])
        self.weights = weights / weights.sum()
        super().__init__(spec, seed)

    def reset(self):
        self.move, self.hold = 0, 0

    def plan(self, view):
        if self.hold == 0:
            self.move = self.rng.choice(len(MOVES), p=self.weights)
            self.hold = self.rng.integers(1, self.max_hold + 1)
        self.hold -= 1
        return self.move, self.rng.random() < self.fire_rate
