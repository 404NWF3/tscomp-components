import torch
import torch.nn as nn


class InvertedLinearSeriesProjection(nn.Module):
    """Project each complete variate time series into a d_model token."""

    def __init__(self, input_features: int, d_model: int, dropout_prob: float):
        super(InvertedLinearSeriesProjection, self).__init__()
        self.value_embedding = nn.Linear(input_features, d_model)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, joined: torch.Tensor) -> torch.Tensor:
        x = self.value_embedding(joined)
        return self.dropout(x)
