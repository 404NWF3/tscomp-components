import torch
import torch.nn as nn


class PDMChannelFeatureMixingComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)
        blocks = []
        for _ in range(cfg.e_layers):
            if self.channel_independence:
                blocks.append(nn.Identity())
            else:
                blocks.append(nn.Sequential(
                    nn.Linear(cfg.d_model, cfg.d_ff),
                    nn.GELU(),
                    nn.Linear(cfg.d_ff, cfg.d_model),
                ))
        self.cross_layers = nn.ModuleList(blocks)

    def forward(self, block_index, season_list, trend_list):
        if self.channel_independence:
            return season_list, trend_list
        layer = self.cross_layers[block_index]
        return (
            [layer(x) for x in season_list],
            [layer(x) for x in trend_list],
        )
