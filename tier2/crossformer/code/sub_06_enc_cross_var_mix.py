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


class RouterCrossVariableMixing(nn.Module):
    def __init__(self, seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        # Match the native CROSSFORMER checkpoint geometry.  Its FFN width
        # is 2*d_model, independently of a possibly misreported cfg.d_ff.
        native_d_ff = 2 * int(d_model)
        self.seg_num = int(seg_num)
        self.factor = int(factor)
        self.dim_sender = AttentionLayer(
            FullAttention(False, factor, attention_dropout=dropout,
                         output_attention=False),
            d_model, n_heads
        )
        self.dim_receiver = AttentionLayer(
            FullAttention(False, factor, attention_dropout=dropout,
                         output_attention=False),
            d_model, n_heads
        )
        self.router = nn.Parameter(
            torch.randn(self.seg_num, self.factor, d_model)
        )
        self.dropout = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.MLP2 = nn.Sequential(
            nn.Linear(d_model, native_d_ff), nn.GELU(),
            nn.Linear(native_d_ff, d_model)
        )

    def forward(self, x):
        batch, variables, segments, d_model = x.shape
        if segments != self.seg_num:
            raise ValueError('segment count does not match the router')

        dim_send = x.permute(0, 2, 1, 3).reshape(
            batch * segments, variables, d_model
        )
        batch_router = (
            self.router.unsqueeze(0)
            .expand(batch, -1, -1, -1)
            .reshape(batch * segments, self.factor, d_model)
        )
        dim_buffer, _ = self.dim_sender(
            batch_router, dim_send, dim_send, attn_mask=None,
            tau=None, delta=None
        )
        dim_receive, _ = self.dim_receiver(
            dim_send, dim_buffer, dim_buffer, attn_mask=None,
            tau=None, delta=None
        )
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)

        dim_enc = dim_enc.reshape(batch, segments, variables, d_model)
        return dim_enc.permute(0, 2, 1, 3).contiguous()
