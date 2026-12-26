import torch
import torch.nn as nn


class Sub13EncFinalNorm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm = nn.LayerNorm(cfg['d_model'])

    def forward(self, x):
        return self.norm(x)
