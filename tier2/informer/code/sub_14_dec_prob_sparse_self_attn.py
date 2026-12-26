import math
import torch
import torch.nn as nn


class _ProbMask(nn.Module):
    def __init__(self, B, H, L_Q, index, scores, device):
        super().__init__()
        mask = torch.triu(
            torch.ones(L_Q, scores.shape[-1], device=device), diagonal=1
        ).bool()
        mask_ex = mask[None, None, :, :].expand(
            B, H, L_Q, scores.shape[-1]
        )
        indicator = mask_ex[
            torch.arange(B, device=device)[:, None, None],
            torch.arange(H, device=device)[None, :, None],
            index,
            :,
        ]
        self.mask = indicator


class _ProbAttention(nn.Module):
    def __init__(self, factor, attention_dropout):
        super().__init__()
        self.factor = factor
        self.scale = None
        self.mask_flag = True
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_qk(self, Q, K, sample_k, n_top):
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k), device=Q.device)
        K_sample = K_expand[
            :, :, torch.arange(L_Q, device=Q.device).unsqueeze(1), index_sample, :
        ]
        Q_K_sample = torch.matmul(
            Q.unsqueeze(-2), K_sample.transpose(-2, -1)
        ).squeeze()
        M = Q_K_sample.max(-1)[0] - torch.div(
            Q_K_sample.sum(-1), L_K
        )
        M_top = M.topk(n_top, sorted=False)[1]
        Q_reduce = Q[
            torch.arange(B, device=Q.device)[:, None, None],
            torch.arange(H, device=Q.device)[None, :, None],
            M_top,
            :,
        ]
        return torch.matmul(Q_reduce, K.transpose(-2, -1)), M_top

    def forward(self, queries, keys, values, attn_mask=None):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape
        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        U_part = self.factor * math.ceil(math.log(max(1, L_K)))
        u = self.factor * math.ceil(math.log(max(1, L_Q)))
        U_part = U_part if U_part < L_K else L_K
        u = u if u < L_Q else L_Q
        scores_top, index = self._prob_qk(
            queries, keys, sample_k=U_part, n_top=u
        )
        scale = self.scale or 1.0 / math.sqrt(D)
        scores_top = scores_top * scale

        context = values.cumsum(dim=-2)
        prob_mask = _ProbMask(
            B, H, L_Q, index, scores_top, values.device
        )
        scores_top.masked_fill_(prob_mask.mask, -float('inf'))
        attn = torch.softmax(scores_top, dim=-1)
        context[
            torch.arange(B, device=values.device)[:, None, None],
            torch.arange(H, device=values.device)[None, :, None],
            index,
            :,
        ] = torch.matmul(attn, values).type_as(context)
        return context.contiguous(), None


class _AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(
            queries, keys, values, attn_mask
        )
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class Sub14DecProbSparseSelfAttn(nn.Module):
    def __init__(self, cfg, layer_index):
        super().__init__()
        self.layer_index = layer_index
        self.self_attention = _AttentionLayer(
            _ProbAttention(
                cfg.get('factor', 5), cfg.get('dropout', 0.1)
            ),
            cfg['d_model'],
            cfg['n_heads'],
        )
        self.norm1 = nn.LayerNorm(cfg['d_model'])
        self.dropout = nn.Dropout(cfg.get('dropout', 0.1))

    def forward(self, x, x_mask=None):
        attended, attn = self.self_attention(
            x, x, x, attn_mask=x_mask
        )
        x = x + self.dropout(attended)
        return self.norm1(x)
