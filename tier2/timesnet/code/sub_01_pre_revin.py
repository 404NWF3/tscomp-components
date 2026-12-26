import torch
import torch.nn as nn


class InstanceRevINNormalizer(nn.Module):
    """Instance normalization (RevIN) stage of the native model.

    The native model normalizes the encoder input per instance and per
    channel *before* the embedding stage and de-normalizes the final
    forecast with exactly the same statistics.  RevIN is used without
    learnable affine parameters (therefore the native ``state_dict`` has
    no RevIN entries), so this stage registers no parameters at all and
    merely carries the collected statistics to the output stage.
    """

    def __init__(self, c_in: int, epsilon: float = 1e-5, subtract_last: bool = False):
        super().__init__()
        self.c_in = int(c_in)
        self.epsilon = float(epsilon)
        self.subtract_last = bool(subtract_last)

    def forward(self, x_enc: torch.Tensor):
        # Statistics are computed over the time axis (dim=1), keeping the
        # channel dimension intact: shape (B, 1, C).
        if self.subtract_last:
            reference = x_enc[:, -1:, :].detach()
        else:
            reference = x_enc.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(
            x_enc.var(dim=1, keepdim=True, unbiased=False) + self.epsilon
        ).detach()
        x_norm = (x_enc - reference) / stdev
        return x_norm, {'mean': reference, 'stdev': stdev}

    def load_native(self, native_sd):
        # RevIN without affine parameters has no state_dict entries.
        return None
