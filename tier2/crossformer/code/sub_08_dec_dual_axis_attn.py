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


class DecoderDualAxisAttention(nn.Module):
    def __init__(self, seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        # The native decoder uses the same 2*d_model feed-forward width as
        # the encoder; its checkpoint tensors are therefore [128, 64],
        # [128], [64, 128], and [64] for d_model=64.
        native_d_ff = 2 * int(d_model)
        self.seg_num = int(seg_num)
        self.factor = int(factor)
        self.time_attention = AttentionLayer(
            FullAttention(False, factor, attention_dropout=dropout,
                         output_attention=False),
            d_model, n_heads
        )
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
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, native_d_ff), nn.GELU(),
            nn.Linear(native_d_ff, d_model)
        )
        self.MLP2 = nn.Sequential(
            nn.Linear(d_model, native_d_ff), nn.GELU(),
            nn.Linear(native_d_ff, d_model)
        )

    def forward(self, x):
        batch, variables, segments, d_model = x.shape
        if segments != self.seg_num:
            raise ValueError('segment count does not match the decoder attention')

        time_in = x.reshape(batch * variables, segments, d_model)
        time_enc, _ = self.time_attention(
            time_in, time_in, time_in, attn_mask=None, tau=None, delta=None
        )
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        dim_send = dim_in.reshape(batch, variables, segments, d_model).permute(
            0, 2, 1, 3
        ).reshape(batch * segments, variables, d_model)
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
