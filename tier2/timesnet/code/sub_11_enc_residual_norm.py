import torch
import torch.nn as nn


class TimesBlockResidualLayerNorm(nn.Module):
    """TimesBlock residual plus the native final LayerNorm.

    Each native TimesBlock adds its period-fused result to the block input.
    The LayerNorm is shared by the model and is applied only after all
    TimesBlocks, rather than after every block.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        block_output: torch.Tensor,
        block_input: torch.Tensor,
    ) -> torch.Tensor:
        return block_output + block_input

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(x)

    def load_native(self, native_sd):
        with torch.no_grad():
            self.layer_norm.weight.copy_(native_sd['layer_norm.weight'])
            self.layer_norm.bias.copy_(native_sd['layer_norm.bias'])
