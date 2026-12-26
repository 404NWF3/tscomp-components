import math
import torch
import torch.nn as nn


class SegmentPadding(nn.Module):
    def __init__(self, seq_len, pred_len, seg_len=12, win_size=2, e_layers=2,
                 enc_in=1, d_model=64, dropout=0.1):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.seg_len = int(seg_len)
        self.win_size = int(win_size)
        self.e_layers = int(e_layers)
        self.enc_in = int(enc_in)
        self.d_model = int(d_model)
        self.dropout = float(dropout)

        self.pad_in_len = math.ceil(self.seq_len / self.seg_len) * self.seg_len
        self.pad_out_len = math.ceil(self.pred_len / self.seg_len) * self.seg_len
        self.in_seg_num = self.pad_in_len // self.seg_len
        # The native forecast decoder uses pad_out_len // seg_len, rather
        # than the separate out_seg_num value used to size the task heads.
        self.out_seg_num = self.pad_out_len // self.seg_len
        self.model_out_seg_num = math.ceil(
            self.in_seg_num / (self.win_size ** (self.e_layers - 1))
        ) if self.e_layers > 0 else self.in_seg_num

        self.padding_patch_layer = nn.ReplicationPad1d(
            (0, self.pad_in_len - self.seq_len)
        )

    def forward(self, x_enc):
        if x_enc.ndim != 3:
            raise ValueError('x_enc must have shape [B, L, D]')
        if x_enc.shape[1] != self.seq_len:
            raise ValueError('x_enc has an unexpected sequence length')
        if x_enc.shape[2] != self.enc_in:
            raise ValueError('x_enc has an unexpected variable dimension')

        x_padded = self.padding_patch_layer(x_enc.permute(0, 2, 1))
        state = {
            'pad_in_len': self.pad_in_len,
            'in_seg_num': self.in_seg_num,
            'pad_out_len': self.pad_out_len,
            'out_seg_num': self.out_seg_num,
            'model_out_seg_num': self.model_out_seg_num,
            'seg_len': self.seg_len,
            'win_size': self.win_size,
            'e_layers': self.e_layers,
            'enc_in': self.enc_in,
            'd_model': self.d_model,
            'dropout': self.dropout,
        }
        return x_padded, state
