import torch
import torch.nn as nn


class FlattenLinearPredictionHead(nn.Module):
    """Flatten patch representations and apply the native linear forecast head."""

    def __init__(
        self,
        d_model: int,
        patch_num: int,
        pred_len: int,
        n_vars: int,
        head_dropout: float = 0.0,
        individual: bool = False,
    ):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars
        self.patch_num = patch_num
        self.pred_len = pred_len

        if individual:
            self.linears = nn.ModuleList(
                [nn.Linear(d_model * patch_num, pred_len) for _ in range(n_vars)]
            )
            self.dropouts = nn.ModuleList(
                [nn.Dropout(head_dropout) for _ in range(n_vars)]
            )
        else:
            self.linear = nn.Linear(d_model * patch_num, pred_len)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        if self.individual:
            outputs = []
            for variable_index in range(self.n_vars):
                flattened = x[:, variable_index, :, :].reshape(batch_size, -1)
                output = self.linears[variable_index](flattened)
                output = self.dropouts[variable_index](output)
                outputs.append(output)
            return torch.stack(outputs, dim=1)

        flattened = x.reshape(batch_size, self.n_vars, -1)
        output = self.linear(flattened)
        return self.dropout(output)
