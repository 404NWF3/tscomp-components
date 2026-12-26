import math
import torch
import torch.nn as nn


class _PositionalEmbedding(nn.Module):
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
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, length):
        return self.pe[:, :length]


class PositionalEmbedding(nn.Module):
    """Owns the independent encoder and decoder positional buffers."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.encoder_position = _PositionalEmbedding(d_model, max_len)
        self.decoder_position = _PositionalEmbedding(d_model, max_len)

    def forward(self, length, branch="encoder"):
        module = (
            self.encoder_position
            if branch == "encoder"
            else self.decoder_position
        )
        return module(length)

    def load_native(self, native_sd):
        mapping = {
            "encoder_position.pe": "enc_embedding.position_embedding.pe",
            "decoder_position.pe": "dec_embedding.position_embedding.pe",
        }
        consumed = set()
        for local_name, native_name in mapping.items():
            if native_name not in native_sd:
                raise KeyError(f"Missing native tensor: {native_name}")
            module_name, tensor_name = local_name.rsplit(".", 1)
            module = getattr(self, module_name)
            getattr(module, tensor_name).copy_(native_sd[native_name])
            consumed.add(native_name)
        return consumed
