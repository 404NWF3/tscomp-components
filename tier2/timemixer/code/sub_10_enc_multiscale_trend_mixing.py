import torch
import torch.nn as nn


class MultiScaleTrendMixing(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers = []
        for index in reversed(range(cfg.down_sampling_layers)):
            input_length = cfg.seq_len // (
                cfg.down_sampling_window ** (index + 1)
            )
            output_length = cfg.seq_len // (
                cfg.down_sampling_window ** index
            )
            layers.append(nn.Sequential(
                nn.Linear(input_length, output_length),
                nn.GELU(),
                nn.Linear(output_length, output_length),
            ))
        self.up_sampling_layers = nn.ModuleList(layers)

    def forward(self, trend_list):
        reversed_list = trend_list.copy()
        reversed_list.reverse()
        out_low = reversed_list[0]
        out_high = reversed_list[1]
        output = [out_low]

        for index in range(len(reversed_list) - 1):
            # Upsampling Linear layers are defined over sequence lengths.
            # Project B x L x D through B x D x L, then restore B x L x D.
            out_high_res = self.up_sampling_layers[index](
                out_low.permute(0, 2, 1)
            ).permute(0, 2, 1)
            out_high = out_high + out_high_res
            out_low = out_high

            if index + 2 <= len(reversed_list) - 1:
                out_high = reversed_list[index + 2]

            # The recombination block consumes B x L x D tensors.  Do not
            # leave these results as B x D x L.
            output.append(out_low)

        output.reverse()
        return output


class MultiScaleTrendMixingComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mixers = nn.ModuleList([
            MultiScaleTrendMixing(cfg) for _ in range(cfg.e_layers)
        ])

    def forward(self, block_index, trend_list):
        return self.mixers[block_index](trend_list)
