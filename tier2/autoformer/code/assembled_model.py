import torch
import torch.nn as nn

from sub_01_pre_ma_decomp import MovingAverageSeriesDecomposition
from sub_02_pre_seg_padding_mean_repeat import DecoderPlaceholderCompletion
from sub_03_emb_conv_wo_pos import CircularConvValueEmbedding
from sub_04_emb_timestamp_embed import TemporalMarkEmbeddingWithDropout
from sub_05_enc_autocorr import EncoderAutoCorrelationLayer
from sub_06_enc_progressive_decomp_enc import EncoderProgressiveDecompositionBlock
from sub_07_enc_custom_layernorm import EncoderSeasonalLayerNorm
from sub_08_dec_autocorr_self import DecoderSelfAutoCorrelationLayer
from sub_09_dec_autocorr_cross import DecoderCrossAutoCorrelationLayer
from sub_10_dec_progressive_decomp_dec import DecoderProgressiveDecompositionBlock
from sub_11_post_channel_indep_head import TrendChannelwiseTemporalProjection
from sub_12_post_linear_head import SeasonalNormalizationLinearHead
from sub_13_post_dual_branch_recon import DualBranchForecastReconstruction


class AssembledFineModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.sub_01 = MovingAverageSeriesDecomposition(cfg.moving_avg)
        self.sub_02 = DecoderPlaceholderCompletion(cfg.label_len, cfg.pred_len)
        self.sub_03 = CircularConvValueEmbedding(
            cfg.enc_in, cfg.dec_in, cfg.d_model
        )
        self.sub_04 = TemporalMarkEmbeddingWithDropout(
            cfg.d_model, cfg.embed, cfg.freq, cfg.dropout
        )
        self.sub_05 = EncoderAutoCorrelationLayer(
            cfg.d_model, cfg.n_heads, cfg.factor, cfg.dropout, cfg.e_layers
        )
        self.sub_06 = EncoderProgressiveDecompositionBlock(
            cfg.d_model, cfg.d_ff, cfg.moving_avg, cfg.dropout,
            cfg.activation, cfg.e_layers
        )
        self.sub_07 = EncoderSeasonalLayerNorm(cfg.d_model)
        self.sub_08 = DecoderSelfAutoCorrelationLayer(
            cfg.d_model, cfg.n_heads, cfg.factor, cfg.dropout, cfg.d_layers
        )
        self.sub_09 = DecoderCrossAutoCorrelationLayer(
            cfg.d_model, cfg.n_heads, cfg.factor, cfg.dropout, cfg.d_layers
        )
        self.sub_10 = DecoderProgressiveDecompositionBlock(
            cfg.d_model, cfg.d_ff, cfg.moving_avg, cfg.dropout,
            cfg.activation, cfg.d_layers
        )
        self.sub_11 = TrendChannelwiseTemporalProjection(
            cfg.d_model, cfg.c_out, cfg.d_layers
        )
        self.sub_12 = SeasonalNormalizationLinearHead(cfg.d_model, cfg.c_out)
        self.sub_13 = DualBranchForecastReconstruction(cfg.pred_len)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x_enc = inputs['x_enc']
        x_mark_enc = inputs['x_mark_enc']
        x_dec = inputs['x_dec']
        x_mark_dec = inputs['x_mark_dec']

        seasonal_history, trend_history = self.sub_01(x_enc)
        seasonal_init, trend_init, mean = self.sub_02(
            seasonal_history, trend_history, x_enc, x_dec
        )

        enc_value_tokens = self.sub_03(x_enc, stream='enc')
        enc_tokens = self.sub_04(
            enc_value_tokens, x_mark_enc, stream='enc'
        )
        for layer_index in range(self.cfg.e_layers):
            enc_attention_output, _ = self.sub_05(enc_tokens, layer_index)
            enc_tokens = self.sub_06(
                enc_tokens, enc_attention_output, layer_index
            )
        enc_out = self.sub_07(enc_tokens)

        dec_value_tokens = self.sub_03(seasonal_init, stream='dec')
        dec_tokens = self.sub_04(
            dec_value_tokens, x_mark_dec, stream='dec'
        )

        # The decoder trend branch is a channel-space branch.  Its initial
        # value therefore remains in the c_out channel space and must not be
        # embedded into d_model space.  Decoder layer trend residuals are
        # projected from d_model to c_out by sub_11 before accumulation.
        trend_accumulator = trend_init

        for layer_index in range(self.cfg.d_layers):
            self_attention_output, _ = self.sub_08(dec_tokens, layer_index)

            dec_tokens, trend1 = self.sub_10(
                dec_tokens,
                self_attention_output,
                layer_index=layer_index,
                mode='self'
            )

            cross_attention_output, _ = self.sub_09(
                dec_tokens, enc_out, layer_index
            )

            dec_tokens, residual_trend_raw = self.sub_10(
                dec_tokens,
                cross_attention_output,
                trend1=trend1,
                layer_index=layer_index,
                mode='cross'
            )
            projected_residual_trend = self.sub_11(
                residual_trend_raw, layer_index
            )
            trend_accumulator = trend_accumulator + projected_residual_trend

        seasonal_prediction = self.sub_12(dec_tokens)
        return self.sub_13(seasonal_prediction, trend_accumulator)

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        self.sub_03.load_native(native_sd)
        self.sub_04.load_native(native_sd)
        self.sub_05.load_native(native_sd)
        self.sub_06.load_native(native_sd)
        self.sub_07.load_native(native_sd)
        self.sub_08.load_native(native_sd)
        self.sub_09.load_native(native_sd)
        self.sub_10.load_native(native_sd)
        self.sub_11.load_native(native_sd)
        self.sub_12.load_native(native_sd)
