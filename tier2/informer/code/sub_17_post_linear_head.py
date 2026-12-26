import torch
import torch.nn as nn


class Sub17PostLinearHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pred_len = cfg['pred_len']
        self.projection = nn.Linear(
            cfg['d_model'], cfg['c_out'], bias=True
        )

    def forward(self, decoder_output):
        full_projection = self.projection(decoder_output)
        return full_projection[:, -self.pred_len:, :]
