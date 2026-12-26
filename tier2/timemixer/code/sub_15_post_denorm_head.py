import torch
import torch.nn as nn


class DenormalizationHeadComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.eps = 1e-5

    def forward(self, dec_out, norm_state):
        state = norm_state['scales'][0]
        if state['non_norm']:
            return dec_out

        mean = state['mean']
        stdev = state['stdev']
        affine_weight = state.get('affine_weight')
        affine_bias = state.get('affine_bias')

        if affine_weight is not None:
            if affine_bias is not None:
                dec_out = dec_out - affine_bias
            dec_out = dec_out / (affine_weight + self.eps * self.eps)

        dec_out = dec_out * stdev
        dec_out = dec_out + mean
        return dec_out
