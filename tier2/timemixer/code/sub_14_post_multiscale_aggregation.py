import torch
import torch.nn as nn


class MultiscalePredictionAggregationComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, dec_out_list):
        return torch.stack(dec_out_list, dim=-1).sum(-1)
