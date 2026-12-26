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


class MovingAverageDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        return x - trend, trend


class DFTDecomposition(nn.Module):
    def __init__(self, top_k=5):
        super().__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x, dim=1)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, _ = torch.topk(freq, k=self.top_k)
        xf[freq <= top_k_freq.min()] = 0
        season = torch.fft.irfft(xf, dim=1)
        return season, x - season


class PDMDecompositionBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layer_norm = nn.LayerNorm(cfg.d_model)
        if cfg.decomp_method == 'moving_avg':
            self.decomposition = MovingAverageDecomposition(cfg.moving_avg)
        elif cfg.decomp_method == 'dft_decomp':
            self.decomposition = DFTDecomposition(cfg.top_k)
        else:
            raise ValueError('decompsition is error')

    def forward(self, enc_out_list):
        season_list = []
        trend_list = []
        for x in enc_out_list:
            season, trend = self.decomposition(x)
            season_list.append(season)
            trend_list.append(trend)
        return season_list, trend_list


class PDMDecompositionComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([
            PDMDecompositionBlock(cfg) for _ in range(cfg.e_layers)
        ])

    def forward(self, block_index, enc_out_list):
        return self.blocks[block_index](enc_out_list)
