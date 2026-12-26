import torch
import torch.nn as nn


class LearnedPatchPositionEncoding(nn.Module):
    """Learnable positional encoding over patch positions."""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]
