import torch
import torch.nn as nn


class DecoderContextConstruction(nn.Module):
    def __init__(self, label_len, pred_len):
        super().__init__()
        self.label_len = label_len
        self.pred_len = pred_len

    def forward(self, normalized_x_enc, x_dec):
        label_context = normalized_x_enc[:, -self.label_len:, :]
        prediction_placeholder = torch.zeros_like(
            x_dec[:, -self.pred_len:, :]
        )
        return torch.cat([label_context, prediction_placeholder], dim=1)

    def load_native(self, native_sd):
        return set()
