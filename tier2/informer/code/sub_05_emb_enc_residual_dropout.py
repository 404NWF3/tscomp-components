import torch
import torch.nn as nn


class Sub05EmbEncResidualDropout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dropout = nn.Dropout(cfg.get('dropout', 0.1))

    def forward(self, value_token, position_token, temporal_token=None):
        if temporal_token is None:
            x = value_token + position_token
        else:
            x = value_token + temporal_token + position_token
        return self.dropout(x)
