import math
import torch
import torch.nn as nn


class _DSAttention(nn.Module):
    def __init__(self, mask_flag=False, dropout_p=0.1):
        super().__init__()
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, queries, keys, values, attn_mask, tau, delta):
        batch, length, heads, head_dim = queries.shape
        source_length = values.shape[1]

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        tau = tau.unsqueeze(1).unsqueeze(1)
        delta = delta.unsqueeze(1).unsqueeze(1)
        scores = scores * tau + delta
        if self.mask_flag:
            if attn_mask is None:
                causal_mask = torch.ones(
                    length, source_length, device=queries.device, dtype=torch.bool
                ).triu(1)
                attn_mask = causal_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3 and attn_mask.shape[0] == batch:
                attn_mask = attn_mask.unsqueeze(1)
            scores = scores.masked_fill(attn_mask, -float("inf"))

        attention = self.dropout(torch.softmax(scores / math.sqrt(head_dim), dim=-1))
        output = torch.einsum("bhls,bshd->blhd", attention, values)
        return output.contiguous()


class _EncoderAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout_p, activation):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.n_heads = n_heads
        self.inner_attention = _DSAttention(
            mask_flag=False, dropout_p=dropout_p
        )
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, tau, delta, attn_mask=None):
        batch, length, _ = x.shape
        source_length = x.shape[1]
        heads = self.n_heads
        queries = self.query_projection(x).view(batch, length, heads, -1)
        keys = self.key_projection(x).view(batch, source_length, heads, -1)
        values = self.value_projection(x).view(batch, source_length, heads, -1)
        attention_output = self.inner_attention(
            queries, keys, values, attn_mask, tau, delta
        )
        attention_output = attention_output.view(batch, length, -1)
        attention_output = self.out_projection(attention_output)
        return self.norm1(x + self.dropout(attention_output)), None


class DestationaryEncoderAttention(nn.Module):
    def __init__(self, d_model, n_heads, e_layers, dropout_p=0.1, activation="relu"):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _EncoderAttentionBlock(
                    d_model, n_heads, 4 * d_model, dropout_p, activation
                )
                for _ in range(e_layers)
            ]
        )

    def forward(self, x, layer_index, tau, delta, attn_mask=None):
        return self.blocks[layer_index](x, tau, delta, attn_mask)

    @torch.no_grad()
    def load_native(self, native_sd):
        consumed = set()
        for index, block in enumerate(self.blocks):
            prefix = f"encoder.attn_layers.{index}"
            local_prefix = f"blocks.{index}"
            mapping = {
                "query_projection.weight": f"{prefix}.attention.query_projection.weight",
                "query_projection.bias": f"{prefix}.attention.query_projection.bias",
                "key_projection.weight": f"{prefix}.attention.key_projection.weight",
                "key_projection.bias": f"{prefix}.attention.key_projection.bias",
                "value_projection.weight": f"{prefix}.attention.value_projection.weight",
                "value_projection.bias": f"{prefix}.attention.value_projection.bias",
                "out_projection.weight": f"{prefix}.attention.out_projection.weight",
                "out_projection.bias": f"{prefix}.attention.out_projection.bias",
                "norm1.weight": f"{prefix}.norm1.weight",
                "norm1.bias": f"{prefix}.norm1.bias",
            }
            for local_suffix, native_name in mapping.items():
                if native_name not in native_sd:
                    raise KeyError(f"Missing native tensor: {native_name}")
                local_name = f"{local_prefix}.{local_suffix}"
                module_name, tensor_name = local_name.rsplit(".", 1)
                module = self
                for part in module_name.split("."):
                    module = getattr(module, part)
                getattr(module, tensor_name).copy_(native_sd[native_name])
                consumed.add(native_name)
        return consumed
