import torch
import torch.nn as nn


class RevINInstanceNormalization(nn.Module):
    """Reversible instance normalization with explicit runtime statistics."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str = "norm"):
        if mode == "norm":
            if self.subtract_last:
                last = x[:, -1, :].unsqueeze(1)
                mean = last
            else:
                mean = torch.mean(x, dim=1, keepdim=True).detach()
            std = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()

            if self.subtract_last:
                normalized = x - mean
            else:
                normalized = x - mean
            normalized = normalized / std
            if self.affine:
                normalized = normalized * self.affine_weight + self.affine_bias

            state = {"mean": mean, "std": std}
            if self.subtract_last:
                state["last"] = mean
            return normalized, state

        if mode == "denorm":
            if not hasattr(self, "_runtime_state"):
                raise RuntimeError("RevIN denorm requires runtime statistics")
            state = self._runtime_state
            output = x
            if self.affine:
                output = (output - self.affine_bias) / self.affine_weight
            output = output * state["std"]
            if self.subtract_last:
                output = output + state["last"]
            else:
                output = output + state["mean"]
            return output

        raise NotImplementedError("Unknown RevIN mode: {}".format(mode))
