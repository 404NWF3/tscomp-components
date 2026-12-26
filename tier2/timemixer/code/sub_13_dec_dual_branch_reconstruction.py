import torch
import torch.nn as nn


class DualBranchResidualReconstructionComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)
        if not self.channel_independence:
            self.projection_layer = nn.Linear(cfg.d_model, cfg.c_out, bias=True)
            self.out_res_layers = nn.ModuleList([
                nn.Linear(
                    cfg.seq_len // (cfg.down_sampling_window ** index),
                    cfg.seq_len // (cfg.down_sampling_window ** index),
                )
                for index in range(cfg.down_sampling_layers + 1)
            ])
            self.regression_layers = nn.ModuleList([
                nn.Linear(
                    cfg.seq_len // (cfg.down_sampling_window ** index),
                    cfg.pred_len,
                )
                for index in range(cfg.down_sampling_layers + 1)
            ])

    def forward(self, dec_latent_list, trend_scales):
        if self.channel_independence:
            return dec_latent_list
        outputs = []
        for index, (dec_out, out_res) in enumerate(zip(dec_latent_list, trend_scales)):
            dec_out = self.projection_layer(dec_out)
            out_res = out_res.permute(0, 2, 1)
            out_res = self.out_res_layers[index](out_res)
            out_res = self.regression_layers[index](out_res).permute(0, 2, 1)
            outputs.append(dec_out + out_res)
        return outputs
