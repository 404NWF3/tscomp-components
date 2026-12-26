import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad_(False)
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


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        # The native TIMEMIXER implementation exposes this convolution as
        # ``tokenConv``. Preserve that exact attribute name so the assembled
        # state_dict uses the native key:
        # enc_embedding.value_embedding.tokenConv.weight
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular',
            bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_in', nonlinearity='leaky_relu'
                )

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class ConvolutionalValueTokenizationComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c_in = 1 if cfg.channel_independence else cfg.enc_in
        self.value_embedding = TokenEmbedding(c_in, cfg.d_model)
        self.position_embedding = PositionalEmbedding(cfg.d_model)

    def forward(self, x):
        # DataEmbedding_wo_pos registers the native sinusoidal position
        # buffer but intentionally does not add it to the value tokens.
        # The buffer must remain registered so it is copied from the native
        # checkpoint under enc_embedding.position_embedding.pe, but it must not
        # participate in the numerical forward path.
        return self.value_embedding(x)
