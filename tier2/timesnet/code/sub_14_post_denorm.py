import torch
import torch.nn as nn


class InstanceRevINDenormalizer(nn.Module):
    """Output slicing plus de-normalization stage of the native model.

    The forecast is first restricted to the prediction horizon and then
    mapped back to the original data scale with the statistics that were
    collected by the normalization stage (RevIN without affine
    parameters).
    """

    def __init__(self, pred_len: int):
        super().__init__()
        self.pred_len = int(pred_len)

    def forward(self, x: torch.Tensor, stats) -> torch.Tensor:
        out = x[:, -self.pred_len:, :]
        if not stats:
            return out
        mean = stats.get('mean', None)
        stdev = stats.get('stdev', None)
        if mean is None or stdev is None:
            return out
        return out * stdev + mean

    def load_native(self, native_sd):
        # No learnable state in the de-normalization stage.
        return None
