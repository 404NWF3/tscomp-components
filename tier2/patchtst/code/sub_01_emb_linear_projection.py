import torch
import torch.nn as nn


class LinearFeatureToChannelProjection(nn.Module):
    """Project external d_model features into the enc_in channel space."""

    def __init__(self, d_model: int, enc_in: int):
        super().__init__()
        self.input_proj = nn.Linear(d_model, enc_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.input_proj(x)
