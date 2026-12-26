import torch
import torch.nn as nn


class MultiScaleSeasonMixing(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers = []
        for index in range(cfg.down_sampling_layers):
            input_length = cfg.seq_len // (cfg.down_sampling_window ** index)
            output_length = cfg.seq_len // (
                cfg.down_sampling_window ** (index + 1)
            )
            layers.append(nn.Sequential(
                nn.Linear(input_length, output_length),
                nn.GELU(),
                nn.Linear(output_length, output_length),
            ))
        self.down_sampling_layers = nn.ModuleList(layers)

    def forward(self, season_list):
        out_high = season_list[0]
        out_low = season_list[1]
        output = [out_high]

        for index in range(len(season_list) - 1):
            # The projection is defined over the temporal dimension.  The
            # feature tensors are B x L x D, so temporarily transpose to
            # B x D x L and restore that layout afterwards.
            out_low_res = self.down_sampling_layers[index](
                out_high.permute(0, 2, 1)
            ).permute(0, 2, 1)
            out_low = out_low + out_low_res
            out_high = out_low

            if index + 2 <= len(season_list) - 1:
                out_low = season_list[index + 2]

            # Keep every mixing result in B x L x D.  Returning B x D x L
            # here makes the subsequent Linear interpret the sequence length
            # as the feature dimension and causes the 896x96 vs 64x128
            # matrix multiplication failure.
            output.append(out_high)

        return output


class MultiScaleSeasonMixingComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mixers = nn.ModuleList([
            MultiScaleSeasonMixing(cfg) for _ in range(cfg.e_layers)
        ])

    def forward(self, block_index, season_list):
        return self.mixers[block_index](season_list)
