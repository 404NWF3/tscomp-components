import torch
import torch.nn as nn


class MultiScaleFuturePredictionComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)
        self.pred_len = cfg.pred_len
        self.c_out = cfg.c_out
        self.enc_in = cfg.enc_in
        self.predict_layers = nn.ModuleList([
            nn.Linear(
                cfg.seq_len // (cfg.down_sampling_window ** index),
                cfg.pred_len,
            )
            for index in range(cfg.down_sampling_layers + 1)
        ])
        if self.channel_independence:
            # The native TIMEMIXER applies projection_layer only once, after
            # all multiscale predictions have been aggregated.  Keeping the
            # module here preserves the canonical native state_dict key while
            # allowing assembled_model to apply it at the correct point.
            self.projection_layer = nn.Linear(cfg.d_model, 1, bias=True)

    def forward(self, batch_size, enc_out_list):
        outputs = []
        for index, enc_out in enumerate(enc_out_list):
            decoded = self.predict_layers[index](
                enc_out.permute(0, 2, 1)
            ).permute(0, 2, 1)
            if self.channel_independence:
                decoded = self.projection_layer(decoded)
                decoded = decoded.reshape(
                    batch_size, self.c_out, self.pred_len
                ).permute(0, 2, 1).contiguous()
            outputs.append(decoded)
        return outputs
