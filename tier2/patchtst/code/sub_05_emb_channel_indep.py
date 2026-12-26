import torch
import torch.nn as nn


class ChannelIndependentGrouping(nn.Module):
    """Flatten batch and channel dimensions for channel-independent processing."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_vars, patch_num, d_model = x.shape
        return x.reshape(batch_size * n_vars, patch_num, d_model)
