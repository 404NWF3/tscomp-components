import torch
import torch.nn as nn


class TemporalMarkChannelConcatenation(nn.Module):
    """Concatenate optional temporal-mark channels with variate tokens."""

    def __init__(self):
        super(TemporalMarkChannelConcatenation, self).__init__()

    def forward(self, x_var: torch.Tensor, x_mark_var=None):
        if x_mark_var is None:
            return x_var
        return torch.cat([x_var, x_mark_var], dim=1)
