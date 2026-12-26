import torch
import torch.nn as nn
from typing import Dict

from sub_01_emb_linear_projection import LinearFeatureProjection
from sub_02_pre_ma_decomp import MovingAverageSeriesDecomposition
from sub_03_enc_channel_indep import ChannelIndependentRouting
from sub_04_enc_linear_temporal import DualBranchTemporalLinear
from sub_05_dec_no_op import DirectForecastDecoderNoOp
from sub_06_post_dual_branch_recon import DualBranchReconstruction


class AssembledFineModel(nn.Module):
    """Fine-grained assembly of the native DLinear backbone."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        seq_len = int(cfg["seq_len"])
        pred_len = int(cfg["pred_len"])
        d_model = int(cfg["d_model"])
        enc_in = int(cfg["enc_in"])
        individual = bool(cfg.get("individual", False))
        kernel_size = int(cfg.get("kernel_size", cfg.get("moving_avg", 25)))

        self.sub_01 = LinearFeatureProjection(d_model, enc_in)
        self.sub_02 = MovingAverageSeriesDecomposition(kernel_size)
        self.sub_03 = ChannelIndependentRouting()
        self.sub_04 = DualBranchTemporalLinear(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            individual=individual
        )
        self.sub_05 = DirectForecastDecoderNoOp()
        self.sub_06 = DualBranchReconstruction()

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = inputs["x"]

        projected_x = self.sub_01(x)
        state_decomp = self.sub_02(projected_x)
        state_channels = self.sub_03(state_decomp)
        state_forecasts = self.sub_04(state_channels)
        state_decoded = self.sub_05(state_forecasts)
        output = self.sub_06(state_decoded)
        return output

    def load_from_native(self, native_sd: Dict[str, torch.Tensor]) -> None:
        """Copy all native DLinear parameters into the six subcomponents."""
        with torch.no_grad():
            self.sub_01.input_proj.weight.copy_(
                native_sd["input_proj.weight"]
            )
            self.sub_01.input_proj.bias.copy_(
                native_sd["input_proj.bias"]
            )

            if self.sub_04.individual:
                for i in range(self.sub_04.enc_in):
                    seasonal_weight_key = f"Linear_Seasonal.{i}.weight"
                    seasonal_bias_key = f"Linear_Seasonal.{i}.bias"
                    trend_weight_key = f"Linear_Trend.{i}.weight"
                    trend_bias_key = f"Linear_Trend.{i}.bias"

                    self.sub_04.Linear_Seasonal[i].weight.copy_(
                        native_sd[seasonal_weight_key]
                    )
                    self.sub_04.Linear_Seasonal[i].bias.copy_(
                        native_sd[seasonal_bias_key]
                    )
                    self.sub_04.Linear_Trend[i].weight.copy_(
                        native_sd[trend_weight_key]
                    )
                    self.sub_04.Linear_Trend[i].bias.copy_(
                        native_sd[trend_bias_key]
                    )
            else:
                self.sub_04.Linear_Seasonal.weight.copy_(
                    native_sd["Linear_Seasonal.weight"]
                )
                self.sub_04.Linear_Seasonal.bias.copy_(
                    native_sd["Linear_Seasonal.bias"]
                )
                self.sub_04.Linear_Trend.weight.copy_(
                    native_sd["Linear_Trend.weight"]
                )
                self.sub_04.Linear_Trend.bias.copy_(
                    native_sd["Linear_Trend.bias"]
                )
