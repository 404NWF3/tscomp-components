import torch
import torch.nn as nn


class LinearTemporalExpansion(nn.Module):
    """Native TimesNet temporal expansion.

    The native projection maps ``seq_len`` to ``seq_len + pred_len``.
    For the audited configuration this is Linear(96, 120), matching the
    native ``predict_linear.weight`` shape ``[120, 96]``.
    """

    def __init__(self, seq_len: int, pred_len: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.output_len = self.seq_len + self.pred_len
        self.predict_linear = nn.Linear(self.seq_len, self.output_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_linear(x.permute(0, 2, 1)).permute(0, 2, 1)

    def load_native(self, native_sd):
        with torch.no_grad():
            self.predict_linear.weight.copy_(native_sd['predict_linear.weight'])
            self.predict_linear.bias.copy_(native_sd['predict_linear.bias'])
