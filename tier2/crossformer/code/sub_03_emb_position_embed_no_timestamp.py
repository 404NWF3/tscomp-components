import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class SegmentAndPatchPositionEmbedding(nn.Module):
    def __init__(self, enc_in, in_seg_num, d_model, dropout=0.1):
        super().__init__()
        self.enc_in = int(enc_in)
        self.in_seg_num = int(in_seg_num)
        self.d_model = int(d_model)
        self.position_embedding = PositionalEmbedding(self.d_model)
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, self.enc_in, self.in_seg_num, self.d_model)
        )
        self.pre_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, patch_tokens, n_vars, state):
        if state['in_seg_num'] != self.in_seg_num:
            raise ValueError('state and position embedding segment counts differ')
        if state['d_model'] != self.d_model:
            raise ValueError('state and position embedding dimensions differ')
        if patch_tokens.shape[0] % n_vars != 0:
            raise ValueError('patch token batch cannot be divided into variables')

        batch_size = patch_tokens.shape[0] // n_vars
        x = patch_tokens + self.position_embedding(patch_tokens)
        x = self.dropout(x)
        x = torch.reshape(
            x, (batch_size, n_vars, self.in_seg_num, self.d_model)
        )
        x = x + self.enc_pos_embedding
        x = self.pre_norm(x)
        return x
