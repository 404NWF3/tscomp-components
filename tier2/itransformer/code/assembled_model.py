import torch
import torch.nn as nn

from sub_01_pre_instance_norm import InstanceSeriesNormalization
from sub_02_emb_inverted_organization import InvertedVariateOrganization
from sub_03_emb_timestamp_concat import TemporalMarkChannelConcatenation
from sub_04_emb_linear_time import InvertedLinearSeriesProjection
from sub_05_enc_multih_head_qkv import MultiHeadQKVProjection
from sub_06_enc_cross_var_mix import CrossVariableAttentionMixer
from sub_07_enc_residual_ffn import EncoderResidualFeedForward
from sub_08_enc_final_norm import EncoderFinalLayerNorm
from sub_09_dec_noop import EncoderOnlyDecoderNoOp
from sub_10_post_linear_head import PerVariateLinearPredictionHead
from sub_11_post_denorm import ForecastDenormalization


def _cfg_get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class AssembledFineModel(nn.Module):
    """Fine-grained, numerically equivalent iTransformer long-term forecaster."""

    def __init__(self, cfg):
        super(AssembledFineModel, self).__init__()
        self.task_name = _cfg_get(cfg, "task_name", "long_term_forecast")
        self.seq_len = int(_cfg_get(cfg, "seq_len"))
        self.pred_len = int(_cfg_get(cfg, "pred_len"))
        self.enc_in = int(_cfg_get(cfg, "enc_in"))
        self.d_model = int(_cfg_get(cfg, "d_model"))
        self.n_heads = int(_cfg_get(cfg, "n_heads"))
        self.e_layers = int(_cfg_get(cfg, "e_layers"))
        self.d_ff = int(_cfg_get(cfg, "d_ff"))
        self.dropout = float(_cfg_get(cfg, "dropout", 0.1))
        self.activation = _cfg_get(cfg, "activation", "relu")

        self.sub_01 = InstanceSeriesNormalization(epsilon=1e-5)
        self.sub_02 = InvertedVariateOrganization()
        self.sub_03 = TemporalMarkChannelConcatenation()
        self.sub_04 = InvertedLinearSeriesProjection(
            input_features=self.seq_len,
            d_model=self.d_model,
            dropout_prob=self.dropout,
        )
        self.sub_05 = MultiHeadQKVProjection(
            e_layers=self.e_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
        )
        self.sub_06 = CrossVariableAttentionMixer(
            e_layers=self.e_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
            attention_dropout=self.dropout,
        )
        self.sub_07 = EncoderResidualFeedForward(
            e_layers=self.e_layers,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout_prob=self.dropout,
            activation=self.activation,
        )
        self.sub_08 = EncoderFinalLayerNorm(d_model=self.d_model)
        self.sub_09 = EncoderOnlyDecoderNoOp()
        self.sub_10 = PerVariateLinearPredictionHead(
            d_model=self.d_model,
            pred_len=self.pred_len,
            num_variates=self.enc_in,
        )
        self.sub_11 = ForecastDenormalization(pred_len=self.pred_len)

    @staticmethod
    def _copy_parameter(module, parameter_name, native_sd, native_key):
        if native_key not in native_sd:
            raise KeyError("Missing native state_dict key: {}".format(native_key))
        parameter = getattr(module, parameter_name)
        with torch.no_grad():
            parameter.copy_(native_sd[native_key])

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        """Copy every selected native parameter into the fine-grained modules."""
        self._copy_parameter(
            self.sub_04.value_embedding,
            "weight",
            native_sd,
            "enc_embedding.value_embedding.weight",
        )
        self._copy_parameter(
            self.sub_04.value_embedding,
            "bias",
            native_sd,
            "enc_embedding.value_embedding.bias",
        )

        for layer_index in range(self.e_layers):
            qkv = self.sub_05.layers[layer_index]
            mixer = self.sub_06.layers[layer_index]
            ffn = self.sub_07.layers[layer_index]
            prefix = "encoder.attn_layers.{}".format(layer_index)

            self._copy_parameter(
                qkv.query_projection,
                "weight",
                native_sd,
                prefix + ".attention.query_projection.weight",
            )
            self._copy_parameter(
                qkv.query_projection,
                "bias",
                native_sd,
                prefix + ".attention.query_projection.bias",
            )
            self._copy_parameter(
                qkv.key_projection,
                "weight",
                native_sd,
                prefix + ".attention.key_projection.weight",
            )
            self._copy_parameter(
                qkv.key_projection,
                "bias",
                native_sd,
                prefix + ".attention.key_projection.bias",
            )
            self._copy_parameter(
                qkv.value_projection,
                "weight",
                native_sd,
                prefix + ".attention.value_projection.weight",
            )
            self._copy_parameter(
                qkv.value_projection,
                "bias",
                native_sd,
                prefix + ".attention.value_projection.bias",
            )
            self._copy_parameter(
                mixer.out_projection,
                "weight",
                native_sd,
                prefix + ".attention.out_projection.weight",
            )
            self._copy_parameter(
                mixer.out_projection,
                "bias",
                native_sd,
                prefix + ".attention.out_projection.bias",
            )

            self._copy_parameter(
                ffn.conv1,
                "weight",
                native_sd,
                prefix + ".conv1.weight",
            )
            self._copy_parameter(
                ffn.conv1,
                "bias",
                native_sd,
                prefix + ".conv1.bias",
            )
            self._copy_parameter(
                ffn.conv2,
                "weight",
                native_sd,
                prefix + ".conv2.weight",
            )
            self._copy_parameter(
                ffn.conv2,
                "bias",
                native_sd,
                prefix + ".conv2.bias",
            )
            self._copy_parameter(
                ffn.norm1,
                "weight",
                native_sd,
                prefix + ".norm1.weight",
            )
            self._copy_parameter(
                ffn.norm1,
                "bias",
                native_sd,
                prefix + ".norm1.bias",
            )
            self._copy_parameter(
                ffn.norm2,
                "weight",
                native_sd,
                prefix + ".norm2.weight",
            )
            self._copy_parameter(
                ffn.norm2,
                "bias",
                native_sd,
                prefix + ".norm2.bias",
            )

        self._copy_parameter(
            self.sub_08.norm,
            "weight",
            native_sd,
            "encoder.norm.weight",
        )
        self._copy_parameter(
            self.sub_08.norm,
            "bias",
            native_sd,
            "encoder.norm.bias",
        )
        self._copy_parameter(
            self.sub_10.projection,
            "weight",
            native_sd,
            "projection.weight",
        )
        self._copy_parameter(
            self.sub_10.projection,
            "bias",
            native_sd,
            "projection.bias",
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x_enc = inputs["x_enc"]
        x_mark_enc = inputs.get("x_mark_enc", None)

        x_norm, normalization_state = self.sub_01(x_enc)
        num_variates = x_norm.shape[2]

        x_var, x_mark_var = self.sub_02(x_norm, x_mark_enc)
        joined = self.sub_03(x_var, x_mark_var)
        token_embeddings = self.sub_04(joined)

        encoded = token_embeddings
        for layer_index in range(self.e_layers):
            queries, keys, values = self.sub_05(encoded, layer_index)
            mixed, _ = self.sub_06(queries, keys, values, layer_index)
            encoded = self.sub_07(encoded, mixed, layer_index)

        encoded = self.sub_08(encoded)
        encoded = self.sub_09(encoded, decoder_context=None)
        prediction = self.sub_10(encoded)
        prediction = self.sub_11(prediction, normalization_state)

        return prediction[:, -self.pred_len:, :]
