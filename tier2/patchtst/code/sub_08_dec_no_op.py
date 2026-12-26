import torch
import torch.nn as nn


class NoOpDecoder(nn.Module):
    """Identity decoder used to make the encoder-only architecture explicit."""

    def __init__(self):
        super().__init__()

    def forward(self, encoded_tokens: torch.Tensor) -> torch.Tensor:
        return encoded_tokens
