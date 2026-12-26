import torch
import torch.nn as nn


class TrendChannelwiseTemporalProjection(nn.Module):
    def __init__(self, d_model, c_out, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv1d(
                in_channels=d_model,
                out_channels=c_out,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode='circular',
                bias=False
            ) for _ in range(num_layers)
        ])

    def forward(self, residual_trend_raw, layer_index):
        projected = self.layers[layer_index](
            residual_trend_raw.permute(0, 2, 1)
        )
        return projected.transpose(1, 2)

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        for i, layer in enumerate(self.layers):
            prefix = 'decoder.layers.' + str(i) + '.projection.'
            self._copy(layer.weight, native_sd[prefix + 'weight'])
