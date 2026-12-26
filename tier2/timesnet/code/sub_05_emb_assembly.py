import torch
import torch.nn as nn


class DataEmbeddingAssembly(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        value_embedding: torch.Tensor,
        position_embedding: torch.Tensor,
        temporal_embedding=None,
    ) -> torch.Tensor:
        if temporal_embedding is None:
            x = value_embedding + position_embedding
        else:
            x = value_embedding + temporal_embedding + position_embedding
        return self.dropout(x)

    def load_native(self, native_sd):
        return None
