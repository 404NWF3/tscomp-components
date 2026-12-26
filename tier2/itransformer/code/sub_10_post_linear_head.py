import torch
import torch.nn as nn


class PerVariateLinearPredictionHead(nn.Module):
    """Shared linear forecasting head over variate tokens."""

    def __init__(self, d_model: int, pred_len: int, num_variates: int):
        super(PerVariateLinearPredictionHead, self).__init__()
        self.pred_len = pred_len
        self.num_variates = num_variates
        self.projection = nn.Linear(d_model, pred_len, bias=True)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        dec_out = self.projection(encoded).permute(0, 2, 1)
        return dec_out[:, :, : self.num_variates]
