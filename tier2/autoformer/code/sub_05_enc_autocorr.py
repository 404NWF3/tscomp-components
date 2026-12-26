import math
import torch
import torch.nn as nn


class AutoCorrelation(nn.Module):
    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def time_delay_agg_training(self, values, corr):
        head = values.shape[1]
        channel = values.shape[2]
        length = values.shape[3]
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            pattern = torch.roll(tmp_values, -int(index[i]), -1)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1)
                .repeat(1, head, channel, length)
            )
        return delays_agg

    def time_delay_agg_inference(self, values, corr):
        # values has shape [B, H, E, L], matching the layout used by
        # Autoformer's native implementation.
        batch, head, channel, length = values.shape
        init_index = torch.arange(length).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        init_index = init_index.repeat(batch, head, channel, 1).to(values.device)
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            # delay[:, i] is [B]. Expand it to [B, 1, 1, 1] so that it
            # broadcasts against init_index with shape [B, H, E, L].
            # The extra trailing singleton is required: using only two
            # unsqueezes produces [B, 1, 1], which broadcasts against the
            # wrong dimension and causes a runtime shape mismatch.
            tmp_delay = init_index + delay[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1)
            pattern = torch.gather(tmp_values, dim=-1, index=tmp_delay)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1)
                .repeat(1, head, channel, length)
            )
        return delays_agg

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        if L > S:
            zeros = torch.zeros_like(queries[:, :(L - S), :]).float()
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]
        q_fft = torch.fft.rfft(
            queries.permute(0, 2, 3, 1).contiguous(), dim=-1
        )
        k_fft = torch.fft.rfft(
            keys.permute(0, 2, 3, 1).contiguous(), dim=-1
        )
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        if self.training:
            V = self.time_delay_agg_training(
                values.permute(0, 2, 3, 1).contiguous(), corr
            ).permute(0, 3, 1, 2)
        else:
            V = self.time_delay_agg_inference(
                values.permute(0, 2, 3, 1).contiguous(), corr
            ).permute(0, 3, 1, 2)
        if self.output_attention:
            return V.contiguous(), corr.permute(0, 3, 1, 2)
        return V.contiguous(), None


class AutoCorrelationProjection(nn.Module):
    def __init__(self, d_model, n_heads, factor, attention_dropout, output_attention=False):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_correlation = AutoCorrelation(
            False, factor, attention_dropout=attention_dropout,
            output_attention=output_attention
        )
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
        out, attention = self.inner_correlation(
            queries, keys, values, attn_mask
        )
        out = out.view(B, L, -1)
        return self.out_projection(out), attention


class EncoderAutoCorrelationLayer(nn.Module):
    def __init__(self, d_model, n_heads, factor, dropout, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            AutoCorrelationProjection(
                d_model, n_heads, factor, dropout, output_attention=False
            ) for _ in range(num_layers)
        ])

    def forward(self, x, layer_index):
        return self.layers[layer_index](x, x, x, attn_mask=None)

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        for i, layer in enumerate(self.layers):
            prefix = 'encoder.attn_layers.' + str(i) + '.attention.'
            for name in (
                'query_projection',
                'key_projection',
                'value_projection',
                'out_projection',
            ):
                module = getattr(layer, name)
                self._copy(module.weight, native_sd[prefix + name + '.weight'])
                self._copy(module.bias, native_sd[prefix + name + '.bias'])
