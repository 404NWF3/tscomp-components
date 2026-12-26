import math
import torch
import torch.nn as nn


class CircularConvValueEmbedding(nn.Module):
    def __init__(self, enc_in, dec_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.enc_token_conv = nn.Conv1d(
            in_channels=enc_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular',
            bias=False
        )
        self.dec_token_conv = nn.Conv1d(
            in_channels=dec_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular',
            bias=False
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_in', nonlinearity='leaky_relu'
                )
        self.register_buffer(
            'enc_position_embedding', self._position_embedding(d_model)
        )
        self.register_buffer(
            'dec_position_embedding', self._position_embedding(d_model)
        )

    @staticmethod
    def _position_embedding(d_model, max_len=5000):
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x, stream='enc'):
        if stream == 'enc':
            convolution = self.enc_token_conv
            position_embedding = self.enc_position_embedding
        else:
            convolution = self.dec_token_conv
            position_embedding = self.dec_position_embedding

        tokens = convolution(x.permute(0, 2, 1)).transpose(1, 2)
        return tokens

    @staticmethod
    def _copy(target, source):
        with torch.no_grad():
            target.copy_(source)

    def load_native(self, native_sd):
        self._copy(
            self.enc_token_conv.weight,
            native_sd['enc_embedding.value_embedding.tokenConv.weight']
        )
        self._copy(
            self.dec_token_conv.weight,
            native_sd['dec_embedding.value_embedding.tokenConv.weight']
        )
        self._copy(
            self.enc_position_embedding,
            native_sd['enc_embedding.position_embedding.pe']
        )
        self._copy(
            self.dec_position_embedding,
            native_sd['dec_embedding.position_embedding.pe']
        )
