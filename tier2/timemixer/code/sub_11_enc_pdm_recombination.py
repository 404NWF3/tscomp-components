import torch
import torch.nn as nn


class PDMRecombinationBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, original_list, season_list, trend_list):
        output = []
        for original, season, trend in zip(original_list, season_list, trend_list):
            merged = season + trend
            merged = original + self.out_cross_layer(merged)
            output.append(merged[:, :original.size(1), :])
        return output


class PDMRecombinationComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([
            PDMRecombinationBlock(cfg) for _ in range(cfg.e_layers)
        ])

    def forward(self, block_index, original_list, season_list, trend_list):
        return self.blocks[block_index](original_list, season_list, trend_list)
