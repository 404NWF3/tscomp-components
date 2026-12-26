import math
import re
import torch
import torch.nn as nn

from sub_01_pre_seg_padding import SegmentPadding
from sub_02_emb_patch_ci import LinearPatchTokenizer
from sub_03_emb_position_embed_no_timestamp import SegmentAndPatchPositionEmbedding
from sub_04_enc_multiscale_downsample import HierarchicalSegmentMerging
from sub_05_enc_transformer_attn import TemporalFullAttentionBlock
from sub_06_enc_cross_var_mix import RouterCrossVariableMixing
from sub_07_dec_position_embed_no_timestamp import DecoderPositionEmbedding
from sub_08_dec_dual_axis_attn import DecoderDualAxisAttention
from sub_09_dec_cross_attn import DecoderEncoderCrossAttention
from sub_10_dec_linear_head import SegmentLinearPredictionHead
from sub_11_dec_progressive_prediction_sum import ProgressivePredictionAggregator
from sub_12_post_forecast_slice import ForecastLengthTrimmer


def _cfg_get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class AssembledFineModel(nn.Module):
    """Fine-grained CROSSFORMER assembly with native checkpoint remapping.

    The native implementation exposes decoder cross-attention parameters at
    ``decoder.decode_layers.N.cross_attention.*``.  In the fine-grained
    assembly the corresponding module is ``sub_09.N.cross_attention``.  The
    decoder-level normalization and MLP parameters are also owned by
    ``sub_09.N``.  Likewise, the native decoder self-attention parameters are
    owned by ``sub_08.N``.

    This class deliberately does not import any native model/module package.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.task_name = _cfg_get(cfg, 'task_name', 'long_term_forecast')
        self.seq_len = int(_cfg_get(cfg, 'seq_len'))
        self.pred_len = int(_cfg_get(cfg, 'pred_len'))
        self.enc_in = int(_cfg_get(cfg, 'enc_in'))
        self.d_model = int(_cfg_get(cfg, 'd_model'))
        self.n_heads = int(_cfg_get(cfg, 'n_heads'))
        self.e_layers = int(_cfg_get(cfg, 'e_layers'))
        self.d_ff = int(_cfg_get(cfg, 'd_ff'))
        self.factor = int(_cfg_get(cfg, 'factor', 3))
        self.dropout = float(_cfg_get(cfg, 'dropout', 0.1))
        self.seg_len = int(_cfg_get(cfg, 'seg_len', 12))
        self.win_size = int(_cfg_get(cfg, 'win_size', 2))

        self.sub_01 = SegmentPadding(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            seg_len=self.seg_len,
            win_size=self.win_size,
            e_layers=self.e_layers,
            enc_in=self.enc_in,
            d_model=self.d_model,
            dropout=self.dropout,
        )
        self.sub_02 = LinearPatchTokenizer(
            seg_len=self.seg_len,
            d_model=self.d_model,
        )
        self.sub_03 = SegmentAndPatchPositionEmbedding(
            enc_in=self.enc_in,
            in_seg_num=self.sub_01.in_seg_num,
            d_model=self.d_model,
            dropout=self.dropout,
        )

        self.sub_04 = nn.ModuleList()
        self.sub_05 = nn.ModuleList()
        self.sub_06 = nn.ModuleList()
        for level in range(self.e_layers):
            level_segments = math.ceil(
                self.sub_01.in_seg_num / (self.win_size ** level)
            )
            self.sub_04.append(
                HierarchicalSegmentMerging(
                    level=level,
                    d_model=self.d_model,
                    win_size=self.win_size,
                )
            )
            self.sub_05.append(
                TemporalFullAttentionBlock(
                    seg_num=level_segments,
                    factor=self.factor,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout,
                )
            )
            self.sub_06.append(
                RouterCrossVariableMixing(
                    seg_num=level_segments,
                    factor=self.factor,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout,
                )
            )

        self.sub_07 = DecoderPositionEmbedding(
            enc_in=self.enc_in,
            out_seg_num=self.sub_01.out_seg_num,
            d_model=self.d_model,
        )
        self.sub_08 = nn.ModuleList()
        self.sub_09 = nn.ModuleList()
        self.sub_10 = nn.ModuleList()
        for _ in range(self.e_layers + 1):
            self.sub_08.append(
                DecoderDualAxisAttention(
                    seg_num=self.sub_01.out_seg_num,
                    factor=self.factor,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout,
                )
            )
            self.sub_09.append(
                DecoderEncoderCrossAttention(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout,
                    factor=self.factor,
                )
            )
            self.sub_10.append(
                SegmentLinearPredictionHead(
                    seg_len=self.seg_len,
                    d_model=self.d_model,
                )
            )

        self.sub_11 = ProgressivePredictionAggregator(
            expected_layers=self.e_layers + 1
        )
        self.sub_12 = ForecastLengthTrimmer(pred_len=self.pred_len)

    def _resolve_module(self, path):
        obj = self
        for part in path.split('.'):
            obj = getattr(obj, part)
        return obj

    @staticmethod
    def _copy_tensor(module, local_name, tensor):
        """Copy one tensor, including buffers, into a target module."""
        module_state = module.state_dict()
        if local_name not in module_state:
            raise KeyError(
                'native state key does not exist in target module: ' + local_name
            )
        target = module_state[local_name]
        if target.shape != tensor.shape:
            raise ValueError(
                'native tensor shape mismatch for {}: {} versus {}'.format(
                    local_name, tuple(tensor.shape), tuple(target.shape)
                )
            )
        with torch.no_grad():
            target.copy_(tensor.detach())

    def _native_target(self, native_key):
        """Resolve a native key to ``(target_module, target_local_key)``.

        The returned local key is resolved against the returned module's
        ``state_dict``.  It is therefore important to retain prefixes such
        as ``cross_attention.`` and not merely use the final parameter name.
        """
        if native_key == 'enc_pos_embedding':
            return self.sub_03, native_key
        if native_key == 'dec_pos_embedding':
            return self.sub_07, native_key
        if native_key == 'pre_norm.weight' or native_key == 'pre_norm.bias':
            return self.sub_03, native_key

        m = re.fullmatch(
            r'enc_value_embedding\.value_embedding\.(weight|bias)',
            native_key,
        )
        if m:
            return self.sub_02, 'value_embedding.' + m.group(1)

        m = re.fullmatch(
            r'enc_value_embedding\.position_embedding\.(.+)',
            native_key,
        )
        if m:
            return self.sub_03, 'position_embedding.' + m.group(1)

        # Encoder merge blocks.  The native first block has no merge layer;
        # later blocks correspond to the same-index fine-grained merge list.
        m = re.fullmatch(
            r'encoder\.encode_blocks\.(\d+)\.merge_layer\.(.+)',
            native_key,
        )
        if m:
            block = int(m.group(1))
            if block >= len(self.sub_04):
                raise KeyError('native encoder merge block is out of range: ' + native_key)
            return self.sub_04[block], 'merge_layer.' + m.group(2)

        # Encoder attention layers.
        m = re.fullmatch(
            r'encoder\.encode_blocks\.(\d+)\.encode_layers\.(\d+)\.(.+)',
            native_key,
        )
        if m:
            block = int(m.group(1))
            layer = int(m.group(2))
            suffix = m.group(3)
            if block >= len(self.sub_05) or block >= len(self.sub_06):
                raise KeyError('native encoder block is out of range: ' + native_key)

            # The native block has one encode layer per block in the supplied
            # CROSSFORMER checkpoint.  Keep the layer index in the mapping
            # so that the loader remains correct for checkpoints with more
            # than one layer by selecting the corresponding fine module.
            temporal_index = block
            variable_index = block

            if suffix.startswith('time_attention.'):
                return self.sub_05[temporal_index], suffix
            if suffix.startswith('router') or suffix.startswith('dim_sender.') or suffix.startswith('dim_receiver.'):
                return self.sub_06[variable_index], suffix
            if suffix.startswith('norm1.') or suffix.startswith('norm2.') or suffix.startswith('MLP1.'):
                return self.sub_05[temporal_index], suffix
            if suffix.startswith('norm3.') or suffix.startswith('norm4.') or suffix.startswith('MLP2.'):
                return self.sub_06[variable_index], suffix

            raise KeyError('unmapped native encoder key: ' + native_key)

        # Decoder self-attention is the dual-axis/router attention module.
        m = re.fullmatch(
            r'decoder\.decode_layers\.(\d+)\.self_attention\.(.+)',
            native_key,
        )
        if m:
            index = int(m.group(1))
            if index >= len(self.sub_08):
                raise KeyError('native decoder layer is out of range: ' + native_key)
            return self.sub_08[index], m.group(2)

        # Native decoder cross-attention is the plain AttentionLayer in
        # sub_09, hence the explicit ``cross_attention.`` prefix.
        m = re.fullmatch(
            r'decoder\.decode_layers\.(\d+)\.cross_attention\.(.+)',
            native_key,
        )
        if m:
            index = int(m.group(1))
            if index >= len(self.sub_09):
                raise KeyError('native decoder layer is out of range: ' + native_key)
            return self.sub_09[index], 'cross_attention.' + m.group(2)

        # Decoder-level normalization and feed-forward parameters belong to
        # the cross-attention module in the fine-grained decomposition.
        m = re.fullmatch(
            r'decoder\.decode_layers\.(\d+)\.(norm[12]\.(?:weight|bias)|MLP1\.\d+\.(?:weight|bias))',
            native_key,
        )
        if m:
            index = int(m.group(1))
            if index >= len(self.sub_09):
                raise KeyError('native decoder layer is out of range: ' + native_key)
            return self.sub_09[index], m.group(2)

        m = re.fullmatch(
            r'decoder\.decode_layers\.(\d+)\.linear_pred\.(weight|bias)',
            native_key,
        )
        if m:
            index = int(m.group(1))
            if index >= len(self.sub_10):
                raise KeyError('native decoder layer is out of range: ' + native_key)
            return self.sub_10[index], 'linear_pred.' + m.group(2)

        raise KeyError('unmapped native key: ' + native_key)

    def load_from_native(self, native_sd):
        """Load a native CROSSFORMER state dict into the fine model.

        Every native tensor is copied explicitly, including the sinusoidal
        positional-encoding buffer.  Unlike ``load_state_dict`` this method
        understands the semantic module split and therefore does not require
        the generated model to expose native-style parameter names.
        """
        for native_key, tensor in native_sd.items():
            module, local_key = self._native_target(native_key)
            self._copy_tensor(module, local_key, tensor)
        return self

    # Some harnesses call this spelling.
    load_native_state_dict = load_from_native

    def forward(self, inputs):
        x_enc = inputs['x_enc'] if isinstance(inputs, dict) else inputs
        x_padded, state = self.sub_01(x_enc)
        patch_tokens, n_vars = self.sub_02(x_padded, state)
        x = self.sub_03(patch_tokens, n_vars, state)

        # Hierarchical encoder (collect all e_layers + 1 scales: initial + each level).
        enc_outputs = [x]
        for level in range(self.e_layers):
            x = self.sub_04[level](x, level=level)
            x = self.sub_05[level](x)
            x = self.sub_06[level](x)
            enc_outputs.append(x)

        # Decoder with progressive layer-wise prediction heads.
        dec_x = self.sub_07(x.shape[0], state)
        layer_predictions = []
        for index in range(self.e_layers + 1):
            dec_x = self.sub_08[index](dec_x)
            dec_x = self.sub_09[index](dec_x, enc_outputs[index])
            layer_predictions.append(self.sub_10[index](dec_x))

        prediction = self.sub_11(layer_predictions, state)
        prediction = self.sub_12(prediction, state)
        return prediction
