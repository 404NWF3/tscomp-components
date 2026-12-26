import torch
import torch.nn as nn


class EmbeddingComposition(nn.Module):
    def __init__(self, dropout_p=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, value_tokens, position, temporal):
        if temporal is None:
            embedded = value_tokens + position
        else:
            embedded = value_tokens + temporal + position
        return self.dropout(embedded)

    def load_native(self, native_sd):
        return set()
