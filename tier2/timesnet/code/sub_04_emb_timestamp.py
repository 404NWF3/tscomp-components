import math
import torch
import torch.nn as nn


class FixedCalendarEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        weight = torch.zeros(c_in, d_model).float()
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        weight[:, 0::2] = torch.sin(position * div_term)
        weight[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x).detach()


class TimestampEmbedding(nn.Module):
    def __init__(self, d_model: int, embed_type: str = 'timeF', freq: str = 'h'):
        super().__init__()
        self.embed_type = embed_type
        self.freq = freq
        if embed_type == 'timeF':
            freq_map = {
                'h': 4,
                't': 5,
                's': 6,
                'm': 1,
                'a': 1,
                'w': 2,
                'd': 3,
                'b': 3,
            }
            self.embed = nn.Linear(freq_map[freq], d_model, bias=False)
            return

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13
        embedding_class = FixedCalendarEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = embedding_class(minute_size, d_model)
        self.hour_embed = embedding_class(hour_size, d_model)
        self.weekday_embed = embedding_class(weekday_size, d_model)
        self.day_embed = embedding_class(day_size, d_model)
        self.month_embed = embedding_class(month_size, d_model)

    def forward(self, x_mark: torch.Tensor):
        if x_mark is None:
            return None
        if self.embed_type == 'timeF':
            return self.embed(x_mark)

        x_mark = x_mark.long()
        minute_x = (
            self.minute_embed(x_mark[:, :, 4])
            if hasattr(self, 'minute_embed')
            else 0.0
        )
        hour_x = self.hour_embed(x_mark[:, :, 3])
        weekday_x = self.weekday_embed(x_mark[:, :, 2])
        day_x = self.day_embed(x_mark[:, :, 1])
        month_x = self.month_embed(x_mark[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x

    def load_native(self, native_sd):
        if self.embed_type == 'timeF':
            with torch.no_grad():
                self.embed.weight.copy_(
                    native_sd['enc_embedding.temporal_embedding.embed.weight']
                )
            return

        prefix = 'enc_embedding.temporal_embedding.'
        modules = {
            'hour_embed': self.hour_embed,
            'weekday_embed': self.weekday_embed,
            'day_embed': self.day_embed,
            'month_embed': self.month_embed,
        }
        if hasattr(self, 'minute_embed'):
            modules['minute_embed'] = self.minute_embed
        for name, module in modules.items():
            suffix = 'emb.weight' if self.embed_type == 'fixed' else 'weight'
            with torch.no_grad():
                module.weight.copy_(native_sd[prefix + name + '.' + suffix])
