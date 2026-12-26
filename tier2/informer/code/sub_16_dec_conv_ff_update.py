import torch
import torch.nn as nn


class Sub16DecConvFfUpdate(nn.Module):
    def __init__(self, cfg, layer_index):
        super().__init__()
        self.layer_index = layer_index
        d_model = cfg['d_model']
        d_ff = cfg.get('d_ff') or 4 * d_model
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(cfg.get('dropout', 0.1))
        self.activation = (
            nn.functional.relu
            if cfg.get('activation', 'relu') == 'relu'
            else nn.functional.gelu
        )

    def forward(self, x):
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y)
