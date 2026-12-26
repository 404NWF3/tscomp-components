import torch
import torch.nn as nn


class SegmentLinearPredictionHead(nn.Module):
    def __init__(self, seg_len=12, d_model=64):
        super().__init__()
        self.seg_len = int(seg_len)
        self.d_model = int(d_model)
        self.linear_pred = nn.Linear(self.d_model, self.seg_len)

    def forward(self, dec_output):
        batch, variables, segments, d_model = dec_output.shape
        prediction = self.linear_pred(dec_output)
        prediction = prediction.reshape(
            batch, variables * segments, self.seg_len
        )
        return prediction
