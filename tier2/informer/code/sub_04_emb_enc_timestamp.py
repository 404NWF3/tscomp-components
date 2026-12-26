import torch
import torch.nn as nn


def _extract_timestamp(value, names):
    if torch.is_tensor(value) or value is None:
        return value
    if isinstance(value, dict):
        for name in names:
            if name in value:
                return value[name]
    return value


class _TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, freq='h'):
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

    def forward(self, x):
        return self.embed(x)


class Sub04EmbEncTimestamp(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.freq = cfg.get('freq', 'h')
        self.temporal_embedding = _TimeFeatureEmbedding(
            cfg['d_model'], self.freq
        )

    def forward(self, x_mark_enc):
        x_mark_enc = _extract_timestamp(
            x_mark_enc, ('x_mark_enc', 'timestamp', 'time_mark')
        )
        if x_mark_enc is None:
            return None
        return self.temporal_embedding(x_mark_enc)
