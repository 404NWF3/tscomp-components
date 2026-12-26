import torch
import torch.nn as nn
from typing import Tuple


class DualBranchReconstruction(nn.Module):
    """Combine seasonal and trend forecasts and restore time-major layout."""

    def forward(
        self,
        state: Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        seasonal_forecasts, trend_forecasts = state
        combined = tuple(
            seasonal + trend
            for seasonal, trend in zip(seasonal_forecasts, trend_forecasts)
        )
        output = torch.stack(combined, dim=1)
        return output.permute(0, 2, 1)
