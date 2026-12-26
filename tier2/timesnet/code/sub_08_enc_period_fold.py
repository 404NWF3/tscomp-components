import torch
import torch.nn as nn


class PeriodFold2D(nn.Module):
    """Fold a sequence using the native TimesNet period ordering.

    Native TimesNet groups the temporal axis as ``(period, period_fold)``
    before converting the result to a 2-D convolution input.  The temporal
    and feature dimensions are consequently ordered as follows:

        (B, T, C) -> (B, period, period_fold, C)
                   -> (B, C, period, period_fold)

    A short zero padding is appended when the sequence length is not an
    exact multiple of the selected period.  The assembled model truncates
    the unfolded branch back to the sequence length before adding the
    block residual.
    """

    def __init__(self, seq_len: int, pred_len: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.target_length = self.seq_len + self.pred_len

    def forward(self, x: torch.Tensor, period: int):
        batch_size, sequence_length, num_variables = x.size()
        period = max(int(period), 1)

        # Keep the native (period, period_fold) temporal ordering.  This is
        # important: using (period_fold, period) changes both the 2-D
        # convolution samples and the order in which the branch is folded
        # back into the residual stream.
        period_fold = (sequence_length + period - 1) // period
        folded_length = period_fold * period

        if folded_length > sequence_length:
            padding = torch.zeros(
                (
                    batch_size,
                    folded_length - sequence_length,
                    num_variables,
                ),
                dtype=x.dtype,
                device=x.device,
            )
            x = torch.cat((x, padding), dim=1)

        folded = x.reshape(
            batch_size, period_fold, period, num_variables
        ).permute(0, 3, 1, 2).contiguous()
        return folded, folded_length

    def load_native(self, native_sd):
        return None
