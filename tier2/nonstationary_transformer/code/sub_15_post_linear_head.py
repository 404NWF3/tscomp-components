import torch
import torch.nn as nn


class ForecastLinearHead(nn.Module):
    def __init__(self, d_model, c_out):
        super().__init__()
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, decoder_hidden):
        return self.projection(decoder_hidden)

    @torch.no_grad()
    def load_native(self, native_sd):
        mapping = {
            "projection.weight": "decoder.projection.weight",
            "projection.bias": "decoder.projection.bias",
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
