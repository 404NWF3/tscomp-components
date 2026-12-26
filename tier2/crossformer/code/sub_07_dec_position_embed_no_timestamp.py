import torch
import torch.nn as nn


class DecoderPositionEmbedding(nn.Module):
    def __init__(self, enc_in, out_seg_num, d_model):
        super().__init__()
        self.enc_in = int(enc_in)
        self.out_seg_num = int(out_seg_num)
        self.d_model = int(d_model)
        self.dec_pos_embedding = nn.Parameter(
            torch.randn(1, self.enc_in, self.out_seg_num, self.d_model)
        )

    def forward(self, batch_size, state=None):
        if state is not None:
            if state['out_seg_num'] != self.out_seg_num:
                raise ValueError('state and decoder position segment counts differ')
            if state['enc_in'] != self.enc_in:
                raise ValueError('state and decoder variable counts differ')
            if state['d_model'] != self.d_model:
                raise ValueError('state and decoder dimensions differ')
        return self.dec_pos_embedding.repeat(int(batch_size), 1, 1, 1)
