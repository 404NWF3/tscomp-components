import torch
import torch.nn as nn


class TrendSeasonalOutputReconstructor(nn.Module):
    def __init__(self, pred_len: int):
        super().__init__()
        self.pred_len = pred_len

    def forward(self, seasonal_part: torch.Tensor, trend_part: torch.Tensor):
        reconstructed = trend_part + seasonal_part
        forecast_slice = reconstructed[:, -self.pred_len:, :]
        return {
            'reconstructed': reconstructed,
            'forecast_slice': forecast_slice,
        }
