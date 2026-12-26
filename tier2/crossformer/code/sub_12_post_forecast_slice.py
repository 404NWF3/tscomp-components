import torch
import torch.nn as nn


class ForecastLengthTrimmer(nn.Module):
    def __init__(self, pred_len):
        super().__init__()
        self.pred_len = int(pred_len)

    def forward(self, prediction, state=None):
        if state is not None and state.get('pred_len', self.pred_len) != self.pred_len:
            raise ValueError('state and trimmer prediction lengths differ')
        return prediction[:, -self.pred_len:, :]
