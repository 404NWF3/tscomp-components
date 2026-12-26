import torch
import torch.nn as nn


class EncoderOnlyDecoderNoOp(nn.Module):
    """Identity placeholder for the encoder-only iTransformer decoder slot."""

    def __init__(self):
        super(EncoderOnlyDecoderNoOp, self).__init__()

    def forward(self, encoded: torch.Tensor, decoder_context=None):
        return encoded
