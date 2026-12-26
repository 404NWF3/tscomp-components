import torch
import torch.nn as nn


class InvertedVariateOrganization(nn.Module):
    """Convert time-major inputs into variate-major token sequences."""

    def __init__(self):
        super(InvertedVariateOrganization, self).__init__()

    def forward(self, x_enc: torch.Tensor, x_mark_enc=None):
        x_var = x_enc.permute(0, 2, 1)
        if x_mark_enc is None:
            x_mark_var = None
        else:
            x_mark_var = x_mark_enc.permute(0, 2, 1)
        return x_var, x_mark_var
