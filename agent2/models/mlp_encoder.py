from torch import nn


class MLPEncoder(nn.Sequential):
    """Exact positions, ammo, timers and offsets for the current decision."""

    def __init__(self, input_dim, output_dim):
        super().__init__(
            nn.Linear(input_dim, output_dim), nn.ReLU(),
            nn.Linear(output_dim, output_dim), nn.ReLU(),
        )
