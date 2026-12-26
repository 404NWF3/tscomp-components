import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(
            kernel_size=kernel_size, stride=1, padding=0
        )

    def forward(self, x):
        front = x[:, 0:1, :].repeat(
            1, (self.kernel_size - 1) // 2, 1
        )
        end = x[:, -1:, :].repeat(
            1, (self.kernel_size - 1) // 2, 1
        )
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class DecoderProgressiveLayer(nn.Module):
    def __init__(self, d_model, d_ff, moving_avg, dropout, activation):
        super().__init__()
        self.conv1 = nn.Conv1d(
            d_model, d_ff, kernel_size=1, bias=False
        )
        self.conv2 = nn.Conv1d(
            d_ff, d_model, kernel_size=1, bias=False
        )
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.decomp3 = SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def apply_self(self, x, self_attention_output):
        x = x + self.dropout(self_attention_output)
        x, trend1 = self.decomp1(x)
        return x, trend1

    def apply_cross(self, x, cross_attention_output, trend1):
        x = x + self.dropout(cross_attention_output)
        x, trend2 = self.decomp2(x)
        y = x
        y = self.dropout(
            self.activation(self.conv1(y.transpose(-1, 1)))
        )
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        x, trend3 = self.decomp3(x + y)
        residual_trend = trend1 + trend2 + trend3
        return x, residual_trend

    def forward(
        self,
        x,
        attention_output,
        layer_index=0,
        mode='self',
        trend1=None
    ):
        if mode == 'self':
            return self.apply_self(x, attention_output)
        if mode == 'cross':
            return self.apply_cross(x, attention_output, trend1)
        raise ValueError("Unknown decoder progressive mode: " + str(mode))


class DecoderProgressiveDecompositionBlock(nn.Module):
    def __init__(
        self, d_model, d_ff, moving_avg, dropout, activation, num_layers
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderProgressiveLayer(
                d_model, d_ff, moving_avg, dropout, activation
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x,
        attention_output,
        layer_index=0,
        mode='self',
        trend1=None
    ):
        if mode == 'self':
            return self.layers[layer_index].apply_self(
                x, attention_output
            )
        if mode == 'cross':
            return self.layers[layer_index].apply_cross(
                x, attention_output, trend1
            )
        raise ValueError("Unknown decoder progressive mode: " + str(mode))

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        for i, layer in enumerate(self.layers):
            prefix = 'decoder.layers.' + str(i) + '.'
            self._copy(
                layer.conv1.weight,
                native_sd[prefix + 'conv1.weight']
            )
            self._copy(
                layer.conv2.weight,
                native_sd[prefix + 'conv2.weight']
            )
