import torch
import torch.nn as nn
import torch.nn.functional as F


class _EncoderResidualFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout_prob: float, activation: str):
        super(_EncoderResidualFeedForward, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_prob)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, new_x: torch.Tensor):
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class EncoderResidualFeedForward(nn.Module):
    """Independent per-layer residual, normalization, and token-wise FFN."""

    def __init__(
        self,
        e_layers: int,
        d_model: int,
        d_ff: int,
        dropout_prob: float,
        activation: str,
    ):
        super(EncoderResidualFeedForward, self).__init__()
        self.layers = nn.ModuleList(
            [
                _EncoderResidualFeedForward(
                    d_model=d_model,
                    d_ff=d_ff,
                    dropout_prob=dropout_prob,
                    activation=activation,
                )
                for _ in range(e_layers)
            ]
        )

    def forward(self, x: torch.Tensor, new_x: torch.Tensor, layer_index: int):
        return self.layers[layer_index](x, new_x)
