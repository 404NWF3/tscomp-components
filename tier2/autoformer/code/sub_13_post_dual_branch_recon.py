import torch
import torch.nn as nn


class DualBranchForecastReconstruction(nn.Module):
    def __init__(self, pred_len):
        super().__init__()
        self.pred_len = pred_len

    def forward(self, seasonal_prediction, trend_prediction):
        forecast = seasonal_prediction + trend_prediction
        return forecast[:, -self.pred_len:, :]
