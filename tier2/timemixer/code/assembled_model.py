import torch
import torch.nn as nn
from types import SimpleNamespace
from collections.abc import Mapping

from sub_01_pre_multiscale_downsample import MultiScaleDownsamplingComponent
from sub_02_pre_series_normalization import MultiScaleSeriesNormalizationComponent
from sub_03_emb_channel_organization import ChannelOrganizationComponent
from sub_04_pre_ma_decomposition import PreprocessingMovingAverageDecompositionComponent
from sub_05_emb_conv_wo_pos import ConvolutionalValueTokenizationComponent
from sub_06_emb_timestamp_embed import TimestampEmbeddingAndDropoutComponent
from sub_07_enc_pdm_decomposition import PDMDecompositionComponent
from sub_08_enc_cross_var_mix import PDMChannelFeatureMixingComponent
from sub_09_enc_multiscale_season_mixing import MultiScaleSeasonMixingComponent
from sub_10_enc_multiscale_trend_mixing import MultiScaleTrendMixingComponent
from sub_11_enc_pdm_recombination import PDMRecombinationComponent
from sub_12_dec_multiscale_prediction import MultiScaleFuturePredictionComponent
from sub_13_dec_dual_branch_reconstruction import DualBranchResidualReconstructionComponent
from sub_14_post_multiscale_aggregation import MultiscalePredictionAggregationComponent
from sub_15_post_denorm_head import DenormalizationHeadComponent


class AssembledFineModel(nn.Module):
    def __init__(self, cfg=None, **kwargs):
        super().__init__()

        if cfg is None:
            cfg = SimpleNamespace()
        elif isinstance(cfg, dict):
            values = dict(cfg)
            values.update(kwargs)
            cfg = SimpleNamespace(**values)
        elif kwargs:
            for name, value in kwargs.items():
                if not hasattr(cfg, name):
                    setattr(cfg, name, value)

        defaults = {
            'enc_in': 1,
            'c_out': 1,
            'seq_len': 96,
            'pred_len': 24,
            'label_len': 0,
            'down_sampling_layers': 2,
            'down_sampling_window': 2,
            'down_sampling_method': 'conv',
            'use_norm': 1,
            'channel_independence': True,
            'moving_avg': 25,
            'd_model': 64,
            'd_ff': 128,
            'embed': 'timeF',
            'freq': 'h',
            'dropout': 0.0,
            'e_layers': 2,
            'decomp_method': 'moving_avg',
            'top_k': 5,
            'max_len': 5000,
        }
        for name, value in defaults.items():
            if not hasattr(cfg, name):
                setattr(cfg, name, value)

        self.cfg = cfg

        object.__setattr__(self, 'sub_01', MultiScaleDownsamplingComponent(cfg))
        object.__setattr__(self, 'sub_02', MultiScaleSeriesNormalizationComponent(cfg))
        object.__setattr__(self, 'sub_03', ChannelOrganizationComponent(cfg))
        object.__setattr__(
            self, 'sub_04', PreprocessingMovingAverageDecompositionComponent(cfg)
        )
        object.__setattr__(self, 'sub_05', ConvolutionalValueTokenizationComponent(cfg))
        object.__setattr__(self, 'sub_06', TimestampEmbeddingAndDropoutComponent(cfg))
        object.__setattr__(self, 'sub_07', PDMDecompositionComponent(cfg))
        object.__setattr__(self, 'sub_08', PDMChannelFeatureMixingComponent(cfg))
        object.__setattr__(self, 'sub_09', MultiScaleSeasonMixingComponent(cfg))
        object.__setattr__(self, 'sub_10', MultiScaleTrendMixingComponent(cfg))
        object.__setattr__(self, 'sub_11', PDMRecombinationComponent(cfg))
        object.__setattr__(self, 'sub_12', MultiScaleFuturePredictionComponent(cfg))
        object.__setattr__(
            self, 'sub_13', DualBranchResidualReconstructionComponent(cfg)
        )
        object.__setattr__(self, 'sub_14', MultiscalePredictionAggregationComponent(cfg))
        object.__setattr__(self, 'sub_15', DenormalizationHeadComponent(cfg))

        # Keep the fine-grained components available for inspection without
        # registering a second copy of their parameters.
        blocks = self.sub_07.blocks
        for index, block in enumerate(blocks):
            block.mixing_multi_scale_season = self.sub_09.mixers[index]
            block.mixing_multi_scale_trend = self.sub_10.mixers[index]
            block.out_cross_layer = self.sub_11.blocks[index].out_cross_layer
        self.pdm_blocks = nn.ModuleList(blocks)

        self.enc_embedding = nn.Module()
        self.enc_embedding.value_embedding = self.sub_05.value_embedding
        self.enc_embedding.position_embedding = self.sub_05.position_embedding
        self.enc_embedding.temporal_embedding = self.sub_06.temporal_embedding

        self.normalize_layers = self.sub_02.normalize_layers
        self.predict_layers = self.sub_12.predict_layers

        if hasattr(self.sub_12, 'projection_layer'):
            self.projection_layer = self.sub_12.projection_layer

    def train(self, mode: bool = True):
        super().train(mode)
        for i in range(1, 16):
            sub = getattr(self, f'sub_{i:02d}', None)
            if isinstance(sub, nn.Module):
                sub.train(mode)
        return self

    @staticmethod
    def _find_tensor(container, names, nested_names=()):
        if isinstance(container, torch.Tensor):
            return container

        if not isinstance(container, Mapping):
            return None

        for name in names:
            if name in container:
                value = container[name]
                if isinstance(value, torch.Tensor):
                    return value
                nested = AssembledFineModel._find_tensor(
                    value, names, nested_names
                )
                if nested is not None:
                    return nested

        for name in nested_names:
            if name in container:
                value = container[name]
                if isinstance(value, torch.Tensor):
                    return value
                nested = AssembledFineModel._find_tensor(
                    value, names, nested_names
                )
                if nested is not None:
                    return nested

        for value in container.values():
            if isinstance(value, torch.Tensor):
                return value
            if isinstance(value, Mapping):
                nested = AssembledFineModel._find_tensor(
                    value, names, nested_names
                )
                if nested is not None:
                    return nested

        return None

    @classmethod
    def _unpack_inputs(cls, inputs):
        if isinstance(inputs, torch.Tensor):
            return inputs, None

        if not isinstance(inputs, Mapping):
            raise TypeError(
                'TIMEMIXER expects a tensor or a mapping containing x_enc; '
                'received {}'.format(type(inputs).__name__)
            )

        x_enc = cls._find_tensor(
            inputs,
            ('x_enc', 'x_encoded', 'encoded', 'values', 'data', 'x'),
            ('inputs', 'batch', 'sample'),
        )
        if x_enc is None:
            raise KeyError(
                "The input mapping does not contain a tensor under 'x_enc'."
            )

        x_mark_enc = cls._find_tensor(
            inputs,
            (
                'x_mark_enc',
                'x_mark',
                'timestamp',
                'timestamps',
                'time_mark',
                'time_features',
            ),
            (),
        )
        return x_enc, x_mark_enc

    def forward(self, inputs):
        x_enc, x_mark_enc = self._unpack_inputs(inputs)
        if not isinstance(x_enc, torch.Tensor):
            raise TypeError('x_enc must be a torch.Tensor.')

        batch_size = x_enc.size(0)

        # Multiscale preparation.
        value_scales, mark_scales = self.sub_01(x_enc, x_mark_enc)
        normalized_scales, norm_state = self.sub_02(value_scales, mode='norm')
        organized_values, organized_marks = self.sub_03(
            normalized_scales, mark_scales
        )
        preprocessing_season, preprocessing_trend = self.sub_04(
            organized_values
        )

        # Embed every independently normalized scale.
        enc_out_list = []
        for index, values in enumerate(organized_values):
            marks = None if organized_marks is None else organized_marks[index]
            tokens = self.sub_05(values)
            tokens = self.sub_06(tokens, marks)
            enc_out_list.append(tokens)

        # Encoder: decomposition, channel mixing, seasonal/trend mixing and
        # recombination are all retained as individually invocable components.
        for block_index in range(self.cfg.e_layers):
            original_list = enc_out_list
            season_list, trend_list = self.sub_07(block_index, original_list)
            season_list, trend_list = self.sub_08(
                block_index, season_list, trend_list
            )
            season_list = self.sub_09(block_index, season_list)
            trend_list = self.sub_10(block_index, trend_list)
            enc_out_list = self.sub_11(
                block_index, original_list, season_list, trend_list
            )

        # Multiscale prediction, residual branch and aggregation.
        decoded_scales = self.sub_12(batch_size, enc_out_list)
        decoded_scales = self.sub_13(
            decoded_scales, preprocessing_trend
        )
        dec_out = self.sub_14(decoded_scales)
        if not self.cfg.channel_independence:
            dec_out = self.projection_layer(dec_out)

        dec_out = self.sub_15(dec_out, norm_state)
        return dec_out

    def load_from_native(self, native_sd):
        own_state = self.state_dict()
        own_names = set(own_state)
        native_names = set(native_sd)

        missing = sorted(own_names - native_names)
        unexpected = sorted(native_names - own_names)
        if missing:
            raise KeyError(
                'Missing native state tensors: ' + ', '.join(missing)
            )
        if unexpected:
            raise KeyError(
                'Unexpected native state tensors: ' + ', '.join(unexpected)
            )

        # strict loading copies parameters and persistent buffers, including
        # enc_embedding.position_embedding.pe, into the canonical module tree.
        self.load_state_dict(native_sd, strict=True)
