import torch
import torch.nn as nn
import torch.nn.functional as F


class ReplicateTailPadding(nn.Module):
    """Apply the native PatchTST replicate tail padding operation."""

    def __init__(self, patch_len: int, stride: int, padding: bool = True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding:
            pad_len = self.patch_len - self.stride
            if pad_len > 0:
                x = F.pad(x, (0, pad_len), mode="replicate")
        return x
