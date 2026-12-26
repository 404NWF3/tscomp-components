import math
import torch
import torch.nn as nn


class FullAttention(nn.Module):
    def __init__(self, mask_flag=False, factor=5, scale=None,
                 attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape
        scale = self.scale or 1.0 / math.sqrt(E)
        scores = torch.einsum('blhe,bshe->bhls', queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                raise ValueError('mask_flag=True requires an attention mask')
            scores.masked_fill_(attn_mask.mask, -float('inf'))
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum('bhls,bshd->blhd', A, values)
        if self.output_attention:
            return V.contiguous(), A
        return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(
            queries, keys, values, attn_mask, tau=tau, delta=delta
        )
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class DecoderEncoderCrossAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, factor=3):
        super().__init__()
        self.d_model = int(d_model)
        self.cross_attention = AttentionLayer(
            FullAttention(False, factor, attention_dropout=dropout,
                         output_attention=False),
            d_model, n_heads
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # The decoder-layer cross-attention FFN in the native CROSSFORMER
        # checkpoint has width d_model (64 for the supplied checkpoint).
        # Its native MLP1.0 tensor is therefore [64, 64], followed by
        # MLP1.2.weight [64, 64].  The encoder and decoder self-attention
        # FFNs are wider, but this top-level decoder cross-attention FFN is
        # not.  Using 2*d_model here caused the native [64, 64] tensor to be
        # loaded into a [128, 64] module.
        native_d_ff = int(d_model)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, native_d_ff), nn.GELU(),
            nn.Linear(native_d_ff, d_model)
        )

    def forward(self, x, cross_state):
        batch, variables, out_segments, d_model = x.shape
        x = x.reshape(batch * variables, out_segments, d_model)
        cross = cross_state.reshape(
            batch * variables, cross_state.shape[2], d_model
        )
        tmp, _ = self.cross_attention(
            x, cross, cross, attn_mask=None, tau=None, delta=None
        )
        x = x + self.dropout(tmp)
        y = x = self.norm1(x)
        y = self.MLP1(y)
        dec_output = self.norm2(x + y)
        return dec_output.reshape(
            batch, variables, out_segments, d_model
        )
