import torch
import torch.nn as nn
from typing import Tuple


class DirectForecastDecoderNoOp(nn.Module):
    """Identity decoder placeholder for DLinear's direct multi-step forecast."""

    def forward(
        self,
        state: Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        return state
