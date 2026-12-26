import torch
import torch.nn as nn


def _extract_tensor(value, names):
    if torch.is_tensor(value):
        return value
    if isinstance(value, dict):
        for name in names:
            candidate = value.get(name)
            if torch.is_tensor(candidate):
                return candidate
        for candidate in value.values():
            if torch.is_tensor(candidate) and candidate.ndim == 3:
                return candidate
    raise TypeError(
        'Expected a tensor or a mapping containing the decoder input, '
        f'but got {type(value).__name__}'
    )


class _TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular',
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu'
                )

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class Sub06EmbDecChannelToken(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.value_embedding = _TokenEmbedding(cfg['dec_in'], cfg['d_model'])

    def forward(self, x_dec):
        x_dec = _extract_tensor(
            x_dec, ('x_dec', 'value_token', 'input', 'data')
        )
        return self.value_embedding(x_dec)
