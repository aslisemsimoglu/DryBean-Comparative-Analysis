
"""Recurrent neural network for multiclass classification."""

import torch
from torch import nn


class RNNClassifier(nn.Module):
    """Classify contextual sequences using a vanilla RNN."""

    def __init__(
        self,
        input_size=16,
        hidden_size=128,
        num_layers=1,
        num_classes=7,
        dropout=0.20,
    ):
        super().__init__()

        self.recurrent = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
        )

        self.dropout = nn.Dropout(p=dropout)

        self.classifier = nn.Linear(
            hidden_size,
            num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.recurrent(x)

        representation = hidden[-1]

        representation = self.dropout(representation)

        return self.classifier(representation)
