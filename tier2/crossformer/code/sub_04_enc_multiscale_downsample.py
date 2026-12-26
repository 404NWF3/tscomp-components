import torch
import torch.nn as nn


class SegMerging(nn.Module):
    def __init__(self, d_model, win_size, norm_layer=nn.LayerNorm):
        super().__init__()
        self.d_model = int(d_model)
        self.win_size = int(win_size)
        self.linear_trans = nn.Linear(self.win_size * self.d_model, self.d_model)
        self.norm = norm_layer(self.win_size * self.d_model)

    def forward(self, x):
        batch_size, ts_d, seg_num, d_model = x.shape
        pad_num = seg_num % self.win_size
        if pad_num != 0:
            pad_num = self.win_size - pad_num
            x = torch.cat((x, x[:, :, -pad_num:, :]), dim=-2)

        seg_to_merge = []
        for i in range(self.win_size):
            seg_to_merge.append(x[:, :, i::self.win_size, :])
        x = torch.cat(seg_to_merge, -1)
        x = self.norm(x)
        x = self.linear_trans(x)
        return x


class HierarchicalSegmentMerging(nn.Module):
    def __init__(self, level, d_model, win_size=2):
        super().__init__()
        self.level = int(level)
        self.d_model = int(d_model)
        self.win_size = int(win_size)
        if self.level > 0 and self.win_size > 1:
            self.merge_layer = SegMerging(self.d_model, self.win_size, nn.LayerNorm)
        else:
            self.merge_layer = None

    def forward(self, x, level=None):
        if level is not None and int(level) != self.level:
            raise ValueError('level does not match this merging component')
        if self.merge_layer is None:
            return x
        return self.merge_layer(x)
