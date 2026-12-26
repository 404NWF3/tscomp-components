import torch
import torch.nn as nn


class InstanceNormalization(nn.Module):
    """Per-sample, per-variable normalization used by the forecast path."""

    def forward(self, x_enc):
        # Keep the same operation order as the native Normalize module: the
        # variance is computed from the original input, rather than from the
        # already centered tensor.
        mean_enc = x_enc.mean(1, keepdim=True).detach()
        std_enc = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        normalized_x = (x_enc - mean_enc) / std_enc
        stats = {"mean": mean_enc, "std": std_enc}
        return normalized_x, stats

    def load_native(self, native_sd):
        return set()
