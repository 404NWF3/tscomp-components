import torch
import torch.nn as nn


class NoOpDecoder(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def load_native(self, native_sd):
        return None
