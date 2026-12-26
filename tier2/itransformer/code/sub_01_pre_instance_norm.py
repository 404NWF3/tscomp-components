import torch
import torch.nn as nn


class InstanceSeriesNormalization(nn.Module):
    """Perform per-series instance normalization and retain its statistics."""

    def __init__(self, epsilon: float = 1e-5):
        super(InstanceSeriesNormalization, self).__init__()
        self.epsilon = epsilon

    def forward(self, x_enc: torch.Tensor):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + self.epsilon
        )
        x_enc /= stdev
        state = {"means": means, "stdev": stdev}
        return x_enc, state
