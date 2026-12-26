import torch
import torch.nn as nn


class Sub01PreNoOp(nn.Module):
    '''Explicit identity component for the long-term-forecast preprocessing slot.'''

    def __init__(self, cfg=None):
        super().__init__()

    def forward(self, state):
        return state
