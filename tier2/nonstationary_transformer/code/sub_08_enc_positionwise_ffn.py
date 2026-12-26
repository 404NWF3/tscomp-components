import torch
import torch.nn as nn
import torch.nn.functional as F


class _EncoderFFNBlock(nn.Module):
    def __init__(self, d_model, d_ff, dropout_p, activation):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class EncoderPositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, e_layers, dropout_p=0.1, activation="relu"):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _EncoderFFNBlock(d_model, d_ff, dropout_p, activation)
                for _ in range(e_layers)
            ]
        )

    def forward(self, x, layer_index):
        return self.blocks[layer_index](x)

    @torch.no_grad()
    def load_native(self, native_sd):
        consumed = set()
        for index, block in enumerate(self.blocks):
            prefix = f"encoder.attn_layers.{index}"
            mapping = {
                "conv1.weight": f"{prefix}.conv1.weight",
                "conv1.bias": f"{prefix}.conv1.bias",
                "conv2.weight": f"{prefix}.conv2.weight",
                "conv2.bias": f"{prefix}.conv2.bias",
                "norm2.weight": f"{prefix}.norm2.weight",
                "norm2.bias": f"{prefix}.norm2.bias",
            }
            for local_suffix, native_name in mapping.items():
                if native_name not in native_sd:
                    raise KeyError(f"Missing native tensor: {native_name}")
                local_name = f"blocks.{index}.{local_suffix}"
                module_name, tensor_name = local_name.rsplit(".", 1)
                module = self
                for part in module_name.split("."):
                    module = getattr(module, part)
                getattr(module, tensor_name).copy_(native_sd[native_name])
                consumed.add(native_name)
        return consumed
