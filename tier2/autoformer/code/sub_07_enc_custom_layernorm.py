import torch
import torch.nn as nn


class EncoderSeasonalLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layernorm = nn.LayerNorm(channels)

    def forward(self, x):
        x_hat = self.layernorm(x)
        bias = torch.mean(x_hat, dim=1).unsqueeze(1).repeat(1, x.shape[1], 1)
        return x_hat - bias

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        self._copy(
            self.layernorm.weight,
            native_sd['encoder.norm.layernorm.weight']
        )
        self._copy(
            self.layernorm.bias,
            native_sd['encoder.norm.layernorm.bias']
        )
