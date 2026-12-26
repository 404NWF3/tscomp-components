import torch
import torch.nn as nn

from sub_01_emb_linear_projection import LinearFeatureToChannelProjection
from sub_02_pre_revin import RevINInstanceNormalization
from sub_03_pre_seg_padding import ReplicateTailPadding
from sub_04_emb_patch_ci import LinearPatchTokenization
from sub_05_emb_channel_indep import ChannelIndependentGrouping
from sub_06_emb_timestamp_embed import LearnedPatchPositionEncoding
from sub_07_enc_transformer_attn import TransformerEncoderLayer
from sub_08_dec_no_op import NoOpDecoder
from sub_09_post_linear_head import FlattenLinearPredictionHead
from sub_10_post_denorm_head import RevINOutputDenormalization


class AssembledFineModel(nn.Module):
    """Fine-grained, independently assembled PatchTST model."""

    def __init__(self, cfg):
        super().__init__()

        self.seq_len = int(cfg.get("seq_len", 96))
        self.pred_len = int(cfg.get("pred_len", 24))
        self.d_model = int(cfg.get("d_model", 256))
        self.enc_in = int(cfg.get("enc_in", cfg.get("c_out", 7)))
        self.n_heads = int(cfg.get("n_heads", 1))
        self.e_layers = int(cfg.get("e_layers", 1))
        self.d_ff = int(cfg.get("d_ff", 1024))
        self.dropout = float(cfg.get("dropout", 0.1))
        self.activation = cfg.get("activation", "gelu")
        self.patch_len = int(cfg.get("patch_len", 16))
        self.stride = int(cfg.get("stride", 8))
        self.revin = bool(cfg.get("revin", True))
        self.affine = bool(cfg.get("affine", True))
        self.subtract_last = bool(cfg.get("subtract_last", False))
        self.individual = bool(cfg.get("individual", False))
        self.head_dropout = float(cfg.get("head_dropout", 0.0))

        padding_patch = cfg.get("padding_patch", "end")
        self.padding_enabled = padding_patch not in (None, False, "none", "no")

        self.sub_01 = LinearFeatureToChannelProjection(
            d_model=self.d_model,
            enc_in=self.enc_in,
        )
        self.sub_02 = RevINInstanceNormalization(
            num_features=self.enc_in,
            eps=1e-5,
            affine=self.affine,
            subtract_last=self.subtract_last,
        )
        self.sub_03 = ReplicateTailPadding(
            patch_len=self.patch_len,
            stride=self.stride,
            padding=self.padding_enabled,
        )
        self.sub_04 = LinearPatchTokenization(
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=self.d_model,
        )
        self.sub_05 = ChannelIndependentGrouping()

        max_patch_num = self.seq_len // self.stride + 1
        self.sub_06 = LearnedPatchPositionEncoding(
            d_model=self.d_model,
            max_len=max_patch_num,
        )
        self.sub_07 = TransformerEncoderLayer(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            e_layers=self.e_layers,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.sub_08 = NoOpDecoder()

        padded_length = self.seq_len
        if self.padding_enabled:
            padded_length += max(self.patch_len - self.stride, 0)
        patch_num = (padded_length - self.patch_len) // self.stride + 1

        self.sub_09 = FlattenLinearPredictionHead(
            d_model=self.d_model,
            patch_num=patch_num,
            pred_len=self.pred_len,
            n_vars=self.enc_in,
            head_dropout=self.head_dropout,
            individual=self.individual,
        )
        self.sub_10 = RevINOutputDenormalization()

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = inputs["x"]

        projected_x = self.sub_01(x)
        normalized_x, revin_state = self.sub_02(projected_x, mode="norm")
        channel_first = normalized_x.permute(0, 2, 1)
        padded_x = self.sub_03(channel_first)
        patch_tokens, patch_num = self.sub_04(padded_x)
        grouped_tokens = self.sub_05(patch_tokens)
        position_encoded_x = self.sub_06(grouped_tokens)

        attn_mask = inputs.get("attn_mask", None)
        encoded_tokens = self.sub_07(position_encoded_x, attn_mask=attn_mask)

        batch_size = x.shape[0]
        n_vars = patch_tokens.shape[1]
        reshaped_tokens = encoded_tokens.reshape(
            batch_size,
            n_vars,
            patch_num,
            self.d_model,
        )
        decoded_tokens = self.sub_08(reshaped_tokens)

        forecast = self.sub_09(decoded_tokens)
        forecast = forecast.permute(0, 2, 1)
        denormalized_forecast = self.sub_10(
            forecast,
            revin_state,
            self.sub_02.affine_weight if self.sub_02.affine else None,
            self.sub_02.affine_bias if self.sub_02.affine else None,
        )
        return denormalized_forecast

    @staticmethod
    def _copy_tensor(target, source):
        # Parameters are leaf tensors with requires_grad=True by default.
        # copy_ is an in-place operation, so it must be executed with
        # gradient tracking disabled when loading native state-dict tensors.
        with torch.no_grad():
            target.copy_(source)

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        """Load all native PatchTST tensors into the component modules."""
        target = self.sub_01.input_proj
        self._copy_tensor(target.weight, native_sd["input_proj.weight"])
        self._copy_tensor(target.bias, native_sd["input_proj.bias"])

        if self.sub_02.affine:
            self._copy_tensor(
                self.sub_02.affine_weight,
                native_sd["revin_layer.affine_weight"],
            )
            self._copy_tensor(
                self.sub_02.affine_bias,
                native_sd["revin_layer.affine_bias"],
            )

        self._copy_tensor(
            self.sub_04.value_embedding.weight,
            native_sd["patch_embedding.value_embedding.weight"],
        )
        self._copy_tensor(
            self.sub_04.value_embedding.bias,
            native_sd["patch_embedding.value_embedding.bias"],
        )

        self._copy_tensor(
            self.sub_06.pe,
            native_sd["pos_encoding.pe"],
        )

        for layer_index, layer in enumerate(self.sub_07.layers):
            prefix = "encoder_layers.{}".format(layer_index)
            self._copy_tensor(
                layer.self_attn.in_proj_weight,
                native_sd[prefix + ".self_attn.in_proj_weight"],
            )
            self._copy_tensor(
                layer.self_attn.in_proj_bias,
                native_sd[prefix + ".self_attn.in_proj_bias"],
            )
            self._copy_tensor(
                layer.self_attn.out_proj.weight,
                native_sd[prefix + ".self_attn.out_proj.weight"],
            )
            self._copy_tensor(
                layer.self_attn.out_proj.bias,
                native_sd[prefix + ".self_attn.out_proj.bias"],
            )
            self._copy_tensor(
                layer.norm1.weight,
                native_sd[prefix + ".norm1.weight"],
            )
            self._copy_tensor(
                layer.norm1.bias,
                native_sd[prefix + ".norm1.bias"],
            )
            self._copy_tensor(
                layer.norm2.weight,
                native_sd[prefix + ".norm2.weight"],
            )
            self._copy_tensor(
                layer.norm2.bias,
                native_sd[prefix + ".norm2.bias"],
            )
            self._copy_tensor(
                layer.ff[0].weight,
                native_sd[prefix + ".ff.0.weight"],
            )
            self._copy_tensor(
                layer.ff[0].bias,
                native_sd[prefix + ".ff.0.bias"],
            )
            self._copy_tensor(
                layer.ff[3].weight,
                native_sd[prefix + ".ff.3.weight"],
            )
            self._copy_tensor(
                layer.ff[3].bias,
                native_sd[prefix + ".ff.3.bias"],
            )

        if self.sub_09.individual:
            for variable_index, linear in enumerate(self.sub_09.linears):
                self._copy_tensor(
                    linear.weight,
                    native_sd["head.linear.{}.weight".format(variable_index)],
                )
                self._copy_tensor(
                    linear.bias,
                    native_sd["head.linear.{}.bias".format(variable_index)],
                )
        else:
            self._copy_tensor(
                self.sub_09.linear.weight,
                native_sd["head.linear.weight"],
            )
            self._copy_tensor(
                self.sub_09.linear.bias,
                native_sd["head.linear.bias"],
            )
