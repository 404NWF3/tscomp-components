import torch
import torch.nn as nn


class DecoderFinalLayerNorm(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x)

    @torch.no_grad()
    def load_native(self, native_sd):
        mapping = {
            "norm.weight": "decoder.norm.weight",
            "norm.bias": "decoder.norm.bias",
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
