import torch
import torch.nn as nn


class EncoderFinalLayerNorm(nn.Module):
    """Apply the encoder's final LayerNorm."""

    def __init__(self, d_model: int):
        super(EncoderFinalLayerNorm, self).__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)
