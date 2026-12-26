import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class PreprocessingMovingAverageDecompositionComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)
        self.decomposition = SeriesDecomposition(cfg.moving_avg)

    def forward(self, value_scales):
        if self.channel_independence:
            return value_scales, None
        season_scales = []
        trend_scales = []
        for x in value_scales:
            season, trend = self.decomposition(x)
            season_scales.append(season)
            trend_scales.append(trend)
        return season_scales, trend_scales
