import torch
import torch.nn as nn


class LinearPatchTokenization(nn.Module):
    """Extract overlapping patches and project each patch to d_model."""

    def __init__(self, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.value_embedding = nn.Linear(patch_len, d_model)

    def forward(self, x: torch.Tensor):
        patch_num = (x.shape[-1] - self.patch_len) // self.stride + 1
        patches = x.unfold(
            dimension=-1,
            size=self.patch_len,
            step=self.stride,
        )
        tokens = self.value_embedding(patches)
        return tokens, patch_num
