import torch
import torch.nn as nn


class ChannelOrganizationComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_independence = bool(cfg.channel_independence)

    def forward(self, normalized_scales, mark_scales):
        value_scales = []
        organized_marks = [] if mark_scales is not None else None
        for index, x in enumerate(normalized_scales):
            if self.channel_independence:
                batch, time, channels = x.size()
                x = x.permute(0, 2, 1).contiguous().reshape(
                    batch * channels, time, 1
                )
                value_scales.append(x)
                if mark_scales is not None:
                    # The flattened value tensor is ordered as
                    # [batch0/channel0, ..., batch0/channelC-1,
                    #  batch1/channel0, ..., batch1/channelC-1].
                    # repeat_interleave preserves that exact ordering;
                    # torch.repeat instead groups equal batches together.
                    organized_marks.append(
                        mark_scales[index].repeat(channels, 1, 1)
                    )
            else:
                value_scales.append(x)
                if mark_scales is not None:
                    organized_marks.append(mark_scales[index])
        return value_scales, organized_marks
