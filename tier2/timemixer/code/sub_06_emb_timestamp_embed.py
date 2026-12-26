import math
import torch
import torch.nn as nn


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        w.requires_grad_(False)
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
        minute_size, hour_size = 4, 24
        weekday_size, day_size, month_size = 7, 32, 13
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
            'a': 1, 'w': 2, 'd': 3, 'b': 3,
        }
        self.embed = nn.Linear(freq_map[freq], d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class TimestampEmbeddingAndDropoutComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.embed == 'timeF':
            self.temporal_embedding = TimeFeatureEmbedding(
                cfg.d_model, embed_type=cfg.embed, freq=cfg.freq
            )
        else:
            self.temporal_embedding = TemporalEmbedding(
                cfg.d_model, embed_type=cfg.embed, freq=cfg.freq
            )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, value_tokens, x_mark=None):
        if x_mark is not None:
            value_tokens = value_tokens + self.temporal_embedding(x_mark)
        return self.dropout(value_tokens)
