import math
import torch
import torch.nn as nn


class _CrossVariableAttentionMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attention_dropout: float):
        super(_CrossVariableAttentionMixer, self).__init__()
        d_values = d_model // n_heads
        self.dropout = nn.Dropout(attention_dropout)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        B, L, H, E = queries.shape
        scale = 1.0 / math.sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        out = V.contiguous().view(B, L, -1)
        out = self.out_projection(out)
        return out, None


class CrossVariableAttentionMixer(nn.Module):
    """Independent per-layer full attention over variate/token dimension."""

    def __init__(self, e_layers: int, d_model: int, n_heads: int, attention_dropout: float):
        super(CrossVariableAttentionMixer, self).__init__()
        self.layers = nn.ModuleList(
            [
                _CrossVariableAttentionMixer(d_model, n_heads, attention_dropout)
                for _ in range(e_layers)
            ]
        )

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        layer_index: int,
    ):
        return self.layers[layer_index](queries, keys, values)
