import torch
import torch.nn as nn


class LinearForecastHead(nn.Module):
    """Native forecast projection from the model width to ``c_out``."""

    def __init__(self, d_model: int, c_out: int):
        super().__init__()
        self.d_model = int(d_model)
        self.c_out = int(c_out)
        self.projection_linear = nn.Linear(self.d_model, self.c_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection_linear(x)

    def load_native(self, native_sd):
        # The native TimesNet state_dict names this final projection
        # ``projection`` rather than ``projection_linear``.  Keep the
        # submodule name used by the fine-grained component while copying
        # from the correctly prefixed native tensors.
        with torch.no_grad():
            self.projection_linear.weight.copy_(
                native_sd['projection.weight']
            )
            self.projection_linear.bias.copy_(
                native_sd['projection.bias']
            )
