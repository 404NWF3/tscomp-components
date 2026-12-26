import torch
import torch.nn as nn


class DecoderPlaceholderCompletion(nn.Module):
    def __init__(self, label_len, pred_len):
        super().__init__()
        self.label_len = label_len
        self.pred_len = pred_len

    def forward(self, seasonal, trend, x_enc, x_dec):
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(
            [x_dec.shape[0], self.pred_len, x_dec.shape[2]],
            device=x_enc.device
        )
        trend_init = torch.cat(
            [trend[:, -self.label_len:, :], mean], dim=1
        )
        seasonal_init = torch.cat(
            [seasonal[:, -self.label_len:, :], zeros], dim=1
        )
        return seasonal_init, trend_init, mean
