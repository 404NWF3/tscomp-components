import torch
import torch.nn as nn
from typing import Tuple


class ChannelIndependentRouting(nn.Module):
    """Route decomposed time series into independent per-channel views."""

    def forward(
        self,
        state: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        seasonal, trend = state
        seasonal_channels = tuple(seasonal[:, :, i] for i in range(seasonal.shape[-1]))
        trend_channels = tuple(trend[:, :, i] for i in range(trend.shape[-1]))
        return seasonal_channels, trend_channels
