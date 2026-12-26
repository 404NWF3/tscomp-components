import os
import sys

import torch
import torch.nn as nn

# ``importlib`` may execute this file without adding its containing directory
# to ``sys.path``. Explicitly registering it makes the sibling component
# modules importable both in-process and in the standalone L2 verifier.
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from sub_01_pre_instance_norm import InstanceNormalization
from sub_02_pre_destationary_factor_learner import DestationaryFactorLearner
from sub_03_emb_channel_dependent import ChannelDependentTokenProjection
from sub_04_emb_timestamp_embed import TimestampEmbedding
from sub_05_emb_positional_embed import PositionalEmbedding
from sub_06_emb_conv_pos import EmbeddingComposition
from sub_07_enc_destationary_attn import DestationaryEncoderAttention
from sub_08_enc_positionwise_ffn import EncoderPositionwiseFeedForward
from sub_09_enc_final_layer_norm import EncoderFinalLayerNorm
from sub_10_dec_context import DecoderContextConstruction
from sub_11_dec_destationary_self_attn import DestationaryDecoderSelfAttention
from sub_12_dec_destationary_cross_attn import DestationaryDecoderCrossAttention
from sub_13_dec_positionwise_ffn import DecoderPositionwiseFeedForward
from sub_14_dec_final_layer_norm import DecoderFinalLayerNorm
from sub_15_post_linear_head import ForecastLinearHead
from sub_16_post_denorm_head import InverseNormalizationHead


def _cfg_get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class AssembledFineModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.task_name = _cfg_get(cfg, "task_name")
        self.pred_len = int(_cfg_get(cfg, "pred_len"))
        self.seq_len = int(_cfg_get(cfg, "seq_len"))
        self.label_len = int(_cfg_get(cfg, "label_len"))
        d_model = int(_cfg_get(cfg, "d_model"))
        n_heads = int(_cfg_get(cfg, "n_heads"))
        e_layers = int(_cfg_get(cfg, "e_layers"))
        d_layers = int(_cfg_get(cfg, "d_layers"))
        d_ff = int(_cfg_get(cfg, "d_ff", 4 * d_model))
        dropout = float(_cfg_get(cfg, "dropout", 0.1))
        activation = _cfg_get(cfg, "activation", "relu")
        embed_type = _cfg_get(cfg, "embed", "timeF")
        freq = _cfg_get(cfg, "freq", "h")
        hidden_dims = list(_cfg_get(cfg, "p_hidden_dims", [d_model, d_model]))

        self.sub_01 = InstanceNormalization()
        self.sub_02 = DestationaryFactorLearner(
            enc_in=int(_cfg_get(cfg, "enc_in")),
            seq_len=self.seq_len,
            hidden_dims=hidden_dims,
            hidden_layers=int(_cfg_get(cfg, "p_hidden_layers")),
        )
        self.sub_03 = ChannelDependentTokenProjection(
            enc_in=int(_cfg_get(cfg, "enc_in")),
            dec_in=int(_cfg_get(cfg, "dec_in")),
            d_model=d_model,
        )
        self.sub_04 = TimestampEmbedding(
            d_model=d_model,
            embed_type=embed_type,
            freq=freq,
        )
        self.sub_05 = PositionalEmbedding(d_model=d_model, max_len=5000)
        self.sub_06 = EmbeddingComposition(dropout_p=dropout)
        self.sub_07 = DestationaryEncoderAttention(
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            dropout_p=dropout,
            activation=activation,
        )
        self.sub_08 = EncoderPositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            e_layers=e_layers,
            dropout_p=dropout,
            activation=activation,
        )
        self.sub_09 = EncoderFinalLayerNorm(d_model=d_model)
        self.sub_10 = DecoderContextConstruction(
            label_len=self.label_len,
            pred_len=self.pred_len,
        )
        self.sub_11 = DestationaryDecoderSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_layers=d_layers,
            dropout_p=dropout,
        )
        self.sub_12 = DestationaryDecoderCrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_layers=d_layers,
            dropout_p=dropout,
        )
        self.sub_13 = DecoderPositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            d_layers=d_layers,
            dropout_p=dropout,
            activation=activation,
        )
        self.sub_14 = DecoderFinalLayerNorm(d_model=d_model)
        self.sub_15 = ForecastLinearHead(
            d_model=d_model,
            c_out=int(_cfg_get(cfg, "c_out")),
        )
        self.sub_16 = InverseNormalizationHead()

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        components = (
            self.sub_01,
            self.sub_02,
            self.sub_03,
            self.sub_04,
            self.sub_05,
            self.sub_06,
            self.sub_07,
            self.sub_08,
            self.sub_09,
            self.sub_10,
            self.sub_11,
            self.sub_12,
            self.sub_13,
            self.sub_14,
            self.sub_15,
            self.sub_16,
        )
        consumed = set()
        for component in components:
            consumed.update(component.load_native(native_sd))

        native_keys = set(native_sd.keys())
        missing = native_keys - consumed
        unexpected = consumed - native_keys
        if missing:
            raise KeyError(f"Native tensors were not migrated: {sorted(missing)}")
        if unexpected:
            raise KeyError(f"Unknown native tensors requested: {sorted(unexpected)}")

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x_enc = inputs["x_enc"]
        x_mark_enc = inputs.get("x_mark_enc")
        x_dec = inputs["x_dec"]
        x_mark_dec = inputs.get("x_mark_dec")

        normalized_x_enc, stats = self.sub_01(x_enc)

        # Both native DSWF learners consume the raw (unnormalized) encoder sequence.
        factors = self.sub_02(x_enc, stats)
        tau = factors["tau"]
        delta = factors["delta"]

        enc_value_tokens = self.sub_03(normalized_x_enc, branch="encoder")
        enc_temporal_result = self.sub_04(x_mark_enc, branch="encoder")
        enc_temporal = enc_temporal_result["temporal"]
        enc_position = self.sub_05(normalized_x_enc.shape[1], branch="encoder")
        enc_hidden = self.sub_06(enc_value_tokens, enc_position, enc_temporal)

        for layer_index in range(len(self.sub_07.blocks)):
            enc_hidden, _ = self.sub_07(
                enc_hidden,
                layer_index,
                tau,
                delta,
                attn_mask=None,
            )
            enc_hidden = self.sub_08(enc_hidden, layer_index)
        encoder_output = self.sub_09(enc_hidden)

        decoder_context = self.sub_10(normalized_x_enc, x_dec)
        dec_value_tokens = self.sub_03(decoder_context, branch="decoder")
        dec_temporal_result = self.sub_04(x_mark_dec, branch="decoder")
        dec_temporal = dec_temporal_result["temporal"]
        dec_length = decoder_context.shape[1]
        dec_position = self.sub_05(dec_length, branch="decoder")
        dec_hidden = self.sub_06(dec_value_tokens, dec_position, dec_temporal)

        causal_mask = torch.ones(
            dec_length,
            dec_length,
            device=dec_hidden.device,
            dtype=torch.bool,
        ).triu(1)
        dec_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        for layer_index in range(len(self.sub_11.blocks)):
            dec_hidden, _ = self.sub_11(
                dec_hidden,
                layer_index,
                tau,
                x_mask=dec_mask,
            )
            dec_hidden, _ = self.sub_12(
                dec_hidden,
                encoder_output,
                layer_index,
                tau,
                delta,
                cross_mask=None,
            )
            dec_hidden = self.sub_13(dec_hidden, layer_index)
        dec_hidden = self.sub_14(dec_hidden)

        forecast_scaled = self.sub_15(dec_hidden)
        forecast_scaled = forecast_scaled[:, -self.pred_len :, :]
        return self.sub_16(forecast_scaled, stats)
