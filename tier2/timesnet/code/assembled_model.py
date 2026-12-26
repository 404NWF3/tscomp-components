import torch
import torch.nn as nn

from sub_01_pre_revin import InstanceRevINNormalizer
from sub_02_emb_conv_tokenization import CircularTokenEmbedding
from sub_03_emb_positional import SinusoidalPositionEmbedding
from sub_04_emb_timestamp import TimestampEmbedding
from sub_05_emb_assembly import DataEmbeddingAssembly
from sub_06_enc_linear_temporal import LinearTemporalExpansion
from sub_07_enc_fft_period import FFTPeriodDetector
from sub_08_enc_period_fold import PeriodFold2D
from sub_09_enc_inception_2d import TimesNetInception2D
from sub_10_enc_period_fusion import AdaptivePeriodFusion
from sub_11_enc_residual_norm import TimesBlockResidualLayerNorm
from sub_12_dec_noop import NoOpDecoder
from sub_13_post_linear_head import LinearForecastHead
from sub_14_post_denorm import InstanceRevINDenormalizer


def _cfg_get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class AssembledFineModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.task_name = _cfg_get(cfg, 'task_name', 'long_term_forecast')
        self.seq_len = int(_cfg_get(cfg, 'seq_len'))
        self.pred_len = int(_cfg_get(cfg, 'pred_len'))
        self.enc_in = int(_cfg_get(cfg, 'enc_in'))
        self.c_out = int(_cfg_get(cfg, 'c_out', self.enc_in))
        self.d_model = int(_cfg_get(cfg, 'd_model'))
        self.d_ff = int(_cfg_get(cfg, 'd_ff'))
        self.e_layers = int(_cfg_get(cfg, 'e_layers', 1))
        self.dropout = float(_cfg_get(cfg, 'dropout', 0.1))
        self.embed = _cfg_get(cfg, 'embed', 'fixed')
        self.freq = _cfg_get(cfg, 'freq', 'h')
        self.top_k = int(_cfg_get(cfg, 'top_k', 3))
        self.num_kernels = int(_cfg_get(cfg, 'num_kernels', 6))

        self.sub_01 = InstanceRevINNormalizer(self.enc_in)
        self.sub_02 = CircularTokenEmbedding(self.enc_in, self.d_model)
        self.sub_03 = SinusoidalPositionEmbedding(self.d_model)
        self.sub_04 = TimestampEmbedding(
            self.d_model, embed_type=self.embed, freq=self.freq
        )
        self.sub_05 = DataEmbeddingAssembly(self.dropout)
        self.sub_06 = LinearTemporalExpansion(self.seq_len, self.pred_len)
        self.sub_07 = FFTPeriodDetector(self.top_k)
        self.sub_08 = PeriodFold2D(self.seq_len, self.pred_len)
        self.sub_09 = TimesNetInception2D(
            self.d_model,
            self.d_ff,
            num_kernels=self.num_kernels,
            e_layers=self.e_layers,
        )
        self.sub_10 = AdaptivePeriodFusion()
        self.sub_11 = TimesBlockResidualLayerNorm(self.d_model)
        self.sub_12 = NoOpDecoder()
        self.sub_13 = LinearForecastHead(self.d_model, self.c_out)
        self.sub_14 = InstanceRevINDenormalizer(self.pred_len)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        x_enc = inputs['x_enc']
        x_mark_enc = inputs.get('x_mark_enc', None)

        x_norm, stats = self.sub_01(x_enc)
        value_embedding = self.sub_02(x_norm)
        position_embedding = self.sub_03(value_embedding)
        temporal_embedding = self.sub_04(x_mark_enc)
        enc_out = self.sub_05(
            value_embedding,
            position_embedding,
            temporal_embedding,
        )

        # Native TimesNet expands the encoded sequence from seq_len to
        # seq_len + pred_len before period processing.
        enc_out = self.sub_06(enc_out)
        sequence_length = enc_out.shape[1]

        for layer_index in range(self.e_layers):
            period_list, period_weight = self.sub_07(enc_out)
            branch_outputs = []
            for period in period_list:
                folded, folded_length = self.sub_08(enc_out, period)
                features = self.sub_09(folded, layer_index)
                branch = self.sub_09.flatten_back(features)
                branch_outputs.append(branch[:, :sequence_length, :])
            fused = self.sub_10(branch_outputs, period_weight)
            enc_out = self.sub_11.normalize(self.sub_11(fused, enc_out))

        decoded = self.sub_12(enc_out)
        projected = self.sub_13(decoded)
        return self.sub_14(projected, stats)

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        self.sub_01.load_native(native_sd)
        self.sub_02.load_native(native_sd)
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
        self.sub_13.load_native(native_sd)
        self.sub_14.load_native(native_sd)


Model = AssembledFineModel
