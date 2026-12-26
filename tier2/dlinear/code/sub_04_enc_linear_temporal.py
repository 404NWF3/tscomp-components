import torch
import torch.nn as nn
from typing import Tuple


class DualBranchTemporalLinear(nn.Module):
    """Apply direct temporal linear mappings to seasonal and trend branches."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        individual: bool = False
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.individual = individual

        if individual:
            self.Linear_Seasonal = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(enc_in)
            ])
            self.Linear_Trend = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(enc_in)
            ])
        else:
            self.Linear_Seasonal = nn.Linear(seq_len, pred_len)
            self.Linear_Trend = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        state: Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        seasonal_channels, trend_channels = state

        if self.individual:
            seasonal_outputs = tuple(
                self.Linear_Seasonal[i](seasonal_channels[i])
                for i in range(self.enc_in)
            )
            trend_outputs = tuple(
                self.Linear_Trend[i](trend_channels[i])
                for i in range(self.enc_in)
            )
        else:
            seasonal_input = torch.stack(seasonal_channels, dim=1)
            trend_input = torch.stack(trend_channels, dim=1)
            seasonal_result = self.Linear_Seasonal(seasonal_input)
            trend_result = self.Linear_Trend(trend_input)
            seasonal_outputs = tuple(
                seasonal_result[:, i, :] for i in range(self.enc_in)
            )
            trend_outputs = tuple(
                trend_result[:, i, :] for i in range(self.enc_in)
            )

        return seasonal_outputs, trend_outputs
