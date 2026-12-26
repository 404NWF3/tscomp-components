import torch
import torch.nn as nn


class RevINOutputDenormalization(nn.Module):
    """Inverse RevIN operation consuming explicit normalization statistics."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        forecast: torch.Tensor,
        state: dict,
        affine_weight: torch.Tensor = None,
        affine_bias: torch.Tensor = None,
    ) -> torch.Tensor:
        output = forecast
        if affine_weight is not None and affine_bias is not None:
            output = (output - affine_bias) / affine_weight
        output = output * state["std"]
        if "last" in state:
            output = output + state["last"]
        else:
            output = output + state["mean"]
        return output
