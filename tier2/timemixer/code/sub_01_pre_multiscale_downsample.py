import torch
import torch.nn as nn


class MultiScaleDownsamplingComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.enc_in = cfg.enc_in
        self.layers = cfg.down_sampling_layers
        self.window = cfg.down_sampling_window
        self.method = cfg.down_sampling_method

    def forward(self, x_enc, x_mark_enc=None):
        if self.method == 'max':
            down_pool = nn.MaxPool1d(self.window, return_indices=False)
        elif self.method == 'avg':
            down_pool = nn.AvgPool1d(self.window)
        elif self.method == 'conv':
            padding = 1 if torch.__version__ >= '1.5.0' else 2
            down_pool = nn.Conv1d(
                in_channels=self.enc_in,
                out_channels=self.enc_in,
                kernel_size=3,
                padding=padding,
                stride=self.window,
                padding_mode='circular',
                bias=False,
            )
        else:
            return [x_enc], [x_mark_enc] if x_mark_enc is not None else None

        x_enc = x_enc.permute(0, 2, 1)
        x_enc_ori = x_enc
        x_mark_ori = x_mark_enc
        x_scales = [x_enc.permute(0, 2, 1)]
        mark_scales = [x_mark_enc] if x_mark_enc is not None else None

        for _ in range(self.layers):
            x_enc_ori = down_pool(x_enc_ori)
            x_scales.append(x_enc_ori.permute(0, 2, 1))
            if x_mark_enc is not None:
                x_mark_ori = x_mark_ori[:, ::self.window, :]
                mark_scales.append(x_mark_ori)
        return x_scales, mark_scales
