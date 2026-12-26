import torch
import torch.nn as nn


class InverseNormalizationHead(nn.Module):
    def forward(self, forecast_scaled, stats):
        return forecast_scaled * stats["std"] + stats["mean"]

    def load_native(self, native_sd):
        return set()
