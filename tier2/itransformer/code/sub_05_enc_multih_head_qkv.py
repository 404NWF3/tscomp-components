import torch
import torch.nn as nn


class _QKVProjection(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super(_QKVProjection, self).__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.n_heads = n_heads
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)

    def forward(self, x: torch.Tensor):
        B, L, _ = x.shape
        H = self.n_heads
        queries = self.query_projection(x).view(B, L, H, -1)
        keys = self.key_projection(x).view(B, L, H, -1)
        values = self.value_projection(x).view(B, L, H, -1)
        return queries, keys, values


class MultiHeadQKVProjection(nn.Module):
    """Independent per-encoder-layer multi-head Q/K/V projections."""

    def __init__(self, e_layers: int, d_model: int, n_heads: int):
        super(MultiHeadQKVProjection, self).__init__()
        self.layers = nn.ModuleList(
            [_QKVProjection(d_model, n_heads) for _ in range(e_layers)]
        )

    def forward(self, x: torch.Tensor, layer_index: int):
        return self.layers[layer_index](x)
