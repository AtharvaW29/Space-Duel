from torch import nn


class GRUEncoder(nn.Module):
    """Single-layer memory over the numerical input. A None state is a fresh match."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)

    def forward(self, sequence, hidden=None):
        return self.gru(sequence, hidden)
