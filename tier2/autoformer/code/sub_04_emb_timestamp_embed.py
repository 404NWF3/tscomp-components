import math
import torch
import torch.nn as nn


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super().__init__()
        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13
        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super().__init__()
        freq_map = {
            'h': 4, 't': 5, 's': 6, 'm': 1,
            'a': 1, 'w': 2, 'd': 3, 'b': 3
        }
        self.embed = nn.Linear(freq_map[freq], d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class TemporalMarkEmbeddingWithDropout(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super().__init__()
        self.embed_type = embed_type
        self.enc_temporal = self._make_temporal(d_model, embed_type, freq)
        self.dec_temporal = self._make_temporal(d_model, embed_type, freq)
        self.enc_dropout = nn.Dropout(dropout)
        self.dec_dropout = nn.Dropout(dropout)

    @staticmethod
    def _make_temporal(d_model, embed_type, freq):
        if embed_type == 'timeF':
            return TimeFeatureEmbedding(d_model, embed_type, freq)
        return TemporalEmbedding(d_model, embed_type, freq)

    def forward(self, value_tokens, x_mark, stream='enc'):
        temporal = self.enc_temporal if stream == 'enc' else self.dec_temporal
        dropout = self.enc_dropout if stream == 'enc' else self.dec_dropout
        if x_mark is None:
            return dropout(value_tokens)
        return dropout(value_tokens + temporal(x_mark))

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def _copy_temporal(self, target, native_prefix, native_sd):
        if self.embed_type == 'timeF':
            self._copy(
                target.embed.weight,
                native_sd[native_prefix + '.embed.weight']
            )
            return
        mapping = {
            'hour_embed': 'hour_embed.weight',
            'weekday_embed': 'weekday_embed.weight',
            'day_embed': 'day_embed.weight',
            'month_embed': 'month_embed.weight'
        }
        for target_name, suffix in mapping.items():
            self._copy(
                getattr(target, target_name).weight,
                native_sd[native_prefix + '.' + suffix]
            )
        if hasattr(target, 'minute_embed'):
            self._copy(
                target.minute_embed.weight,
                native_sd[native_prefix + '.minute_embed.weight']
            )

    def load_native(self, native_sd):
        self._copy_temporal(
            self.enc_temporal, 'enc_embedding.temporal_embedding', native_sd
        )
        self._copy_temporal(
            self.dec_temporal, 'dec_embedding.temporal_embedding', native_sd
        )
