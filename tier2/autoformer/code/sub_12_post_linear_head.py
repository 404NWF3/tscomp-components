import torch
import torch.nn as nn


class SeasonalNormalizationLinearHead(nn.Module):
    def __init__(self, d_model, c_out):
        super().__init__()
        self.layernorm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, seasonal_output):
        x_hat = self.layernorm(seasonal_output)
        bias = torch.mean(x_hat, dim=1).unsqueeze(1).repeat(1, seasonal_output.shape[1], 1)
        return self.projection(x_hat - bias)

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        self._copy(
            self.layernorm.weight,
            native_sd['decoder.norm.layernorm.weight']
        )
        self._copy(
            self.layernorm.bias,
            native_sd['decoder.norm.layernorm.bias']
        )
        self._copy(
            self.projection.weight,
            native_sd['decoder.projection.weight']
        )
        self._copy(
            self.projection.bias,
            native_sd['decoder.projection.bias']
        )
