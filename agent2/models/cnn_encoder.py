import torch


class CNNEncoder(torch.nn.Module):
    """Two pooled convolutions over the occupancy grid."""

    def __init__(self, input_channels, output_dim, input_size=(20, 30)):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        height, width = input_size
        self.fc = torch.nn.Linear(64 * (height // 4) * (width // 4), output_dim)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        return torch.relu(self.fc(x.flatten(1)))
