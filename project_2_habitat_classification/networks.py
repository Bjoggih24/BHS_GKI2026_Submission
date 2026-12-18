"""Shared checkpoint architectures for the submitted neural networks."""

from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.net(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_mlp(params: dict, input_dim: int, num_classes: int) -> nn.Module:
    hidden_dims = params.get("hidden_dims", [256, 128])
    dropout = float(params.get("dropout", 0.2))
    use_batch_norm = bool(params.get("batch_norm", False))
    layers = []
    in_dim = input_dim
    for h in hidden_dims:
        h = int(h)
        layers.append(nn.Linear(in_dim, h))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = h
    layers.append(nn.Linear(in_dim, num_classes))
    return nn.Sequential(*layers)
