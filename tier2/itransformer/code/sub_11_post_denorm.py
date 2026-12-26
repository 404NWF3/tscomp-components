import torch
import torch.nn as nn


class ForecastDenormalization(nn.Module):
    """Restore forecasts to the original per-variate scale."""

    def __init__(self, pred_len: int):
        super(ForecastDenormalization, self).__init__()
        self.pred_len = pred_len

    def forward(self, prediction: torch.Tensor, state: dict) -> torch.Tensor:
        means = state["means"]
        stdev = state["stdev"]
        stdev_expanded = stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        means_expanded = means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return prediction * stdev_expanded + means_expanded
