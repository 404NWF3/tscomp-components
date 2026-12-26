import torch
import torch.nn as nn


class LinearFeatureProjection(nn.Module):
    """Project the model feature dimension to the business channel dimension."""

    def __init__(self, d_model: int, enc_in: int):
        super().__init__()
        self.d_model = d_model
        self.enc_in = enc_in
        self.input_proj = nn.Linear(d_model, enc_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model) -> (B, L, enc_in)
        return self.input_proj(x)
