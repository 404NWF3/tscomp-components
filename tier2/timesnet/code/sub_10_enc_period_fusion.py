import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptivePeriodFusion(nn.Module):
    """Adaptive softmax-weighted period aggregation matching native TimesNet."""

    def forward(
        self,
        branch_outputs,
        period_weight: torch.Tensor,
    ) -> torch.Tensor:
        if not branch_outputs:
            raise ValueError('branch_outputs must not be empty')
        res = torch.stack(branch_outputs, dim=-1)  # [B, T, C, k]
        B, T, C, _ = res.shape
        pw = F.softmax(period_weight, dim=1)  # [B, k]
        pw = pw.unsqueeze(1).unsqueeze(1).repeat(1, T, C, 1)
        return torch.sum(res * pw, dim=-1)

    def load_native(self, native_sd):
        return None
