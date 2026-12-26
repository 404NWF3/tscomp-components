import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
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


class EncoderProgressiveLayer(nn.Module):
    def __init__(self, d_model, d_ff, moving_avg, dropout, activation):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x, attention_output):
        x = x + self.dropout(attention_output)
        x, _ = self.decomp1(x)
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        residual, _ = self.decomp2(x + y)
        return residual


class EncoderProgressiveDecompositionBlock(nn.Module):
    def __init__(self, d_model, d_ff, moving_avg, dropout, activation, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderProgressiveLayer(
                d_model, d_ff, moving_avg, dropout, activation
            ) for _ in range(num_layers)
        ])

    def forward(self, x, attention_output, layer_index):
        return self.layers[layer_index](x, attention_output)

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        for i, layer in enumerate(self.layers):
            prefix = 'encoder.attn_layers.' + str(i) + '.'
            self._copy(layer.conv1.weight, native_sd[prefix + 'conv1.weight'])
            self._copy(layer.conv2.weight, native_sd[prefix + 'conv2.weight'])
