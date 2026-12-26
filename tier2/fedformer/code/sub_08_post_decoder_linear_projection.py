import torch
import torch.nn as nn


class DecoderLinearProjectionHead(nn.Linear):
    def __init__(self, d_model: int, c_out: int):
        super().__init__(in_features=d_model, out_features=c_out, bias=True)

    def forward(self, decoder_projection_input: torch.Tensor) -> torch.Tensor:
        return super().forward(decoder_projection_input)
