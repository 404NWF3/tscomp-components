import torch
import torch.nn as nn


class LinearPatchTokenizer(nn.Module):
    def __init__(self, seg_len=12, d_model=64):
        super().__init__()
        self.seg_len = int(seg_len)
        self.d_model = int(d_model)
        self.value_embedding = nn.Linear(self.seg_len, self.d_model, bias=False)

    def forward(self, x_padded, state):
        if state['seg_len'] != self.seg_len:
            raise ValueError('state and tokenizer segment lengths differ')
        if state['d_model'] != self.d_model:
            raise ValueError('state and tokenizer model dimensions differ')

        n_vars = x_padded.shape[1]
        patches = x_padded.unfold(
            dimension=-1, size=self.seg_len, step=self.seg_len
        )
        patches = torch.reshape(
            patches, (patches.shape[0] * patches.shape[1], patches.shape[2], patches.shape[3])
        )
        patch_tokens = self.value_embedding(patches)
        return patch_tokens, int(n_vars)
