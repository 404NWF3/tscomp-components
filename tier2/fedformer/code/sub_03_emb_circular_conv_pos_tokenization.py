import math

import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model: int, freq: str = 'h'):
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


class CircularConvTokenizationAdapter(nn.Module):
    def __init__(
        self,
        encoder_position_embedding,
        decoder_position_embedding,
        encoder_temporal_embedding,
        decoder_temporal_embedding,
        dropout: float,
    ):
        super().__init__()
        self.encoder_position_embedding = encoder_position_embedding
        self.decoder_position_embedding = decoder_position_embedding
        self.encoder_temporal_embedding = encoder_temporal_embedding
        self.decoder_temporal_embedding = decoder_temporal_embedding
        self.encoder_dropout = nn.Dropout(p=dropout)
        self.decoder_dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        value_embedding: torch.Tensor,
        x_mark: torch.Tensor | None,
        role: str = 'encoder',
    ) -> torch.Tensor:
        if role == 'encoder':
            position_embedding = self.encoder_position_embedding
            temporal_embedding = self.encoder_temporal_embedding
            dropout = self.encoder_dropout
        elif role == 'decoder':
            position_embedding = self.decoder_position_embedding
            temporal_embedding = self.decoder_temporal_embedding
            dropout = self.decoder_dropout
        else:
            raise ValueError('role must be encoder or decoder')

        x = value_embedding + position_embedding(value_embedding)
        if x_mark is not None:
            x = x + temporal_embedding(x_mark)
        return dropout(x)
