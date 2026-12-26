import torch
import torch.nn as nn


class FFTPeriodDetector(nn.Module):
    def __init__(self, top_k: int = 3):
        super().__init__()
        self.top_k = int(top_k)

    def forward(self, x: torch.Tensor):
        xf = torch.fft.rfft(x, dim=1)
        frequency_list = abs(xf).mean(0).mean(-1)
        frequency_list = frequency_list.clone()
        frequency_list[0] = 0
        _, top_list = torch.topk(frequency_list, self.top_k)
        top_indices = top_list.detach().to(device=x.device, dtype=torch.long)
        period = torch.div(
            x.shape[1], top_indices, rounding_mode='floor'
        ).detach().cpu().numpy()
        period_weight = abs(xf).mean(-1)[:, top_indices]
        return period, period_weight

    def load_native(self, native_sd):
        return None
