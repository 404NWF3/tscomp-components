import torch
import torch.nn as nn

from sub_01_pre_no_op import Sub01PreNoOp
from sub_02_emb_enc_channel_token import Sub02EmbEncChannelToken
from sub_03_emb_enc_conv_pos import Sub03EmbEncConvPos
from sub_04_emb_enc_timestamp import Sub04EmbEncTimestamp
from sub_05_emb_enc_residual_dropout import Sub05EmbEncResidualDropout
from sub_06_emb_dec_channel_token import Sub06EmbDecChannelToken
from sub_07_emb_dec_conv_pos import Sub07EmbDecConvPos
from sub_08_emb_dec_timestamp import Sub08EmbDecTimestamp
from sub_09_emb_dec_residual_dropout import Sub09EmbDecResidualDropout
from sub_10_enc_prob_sparse_layer import Sub10EncProbSparseLayer
from sub_11_enc_multiscale_downsample import Sub11EncMultiscaleDownsample
from sub_12_enc_no_cross_var_attn import Sub12EncNoCrossVarAttn
from sub_13_enc_final_norm import Sub13EncFinalNorm
from sub_14_dec_prob_sparse_self_attn import Sub14DecProbSparseSelfAttn
from sub_15_dec_prob_sparse_cross_attn import Sub15DecProbSparseCrossAttn
from sub_16_dec_conv_ff_update import Sub16DecConvFfUpdate
from sub_17_post_linear_head import Sub17PostLinearHead


class AssembledFineModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg) if isinstance(cfg, dict) else cfg

        self.sub_01 = Sub01PreNoOp(self._cfg())
        self.sub_02 = Sub02EmbEncChannelToken(self._cfg())
        self.sub_03 = Sub03EmbEncConvPos(self._cfg())
        self.sub_04 = Sub04EmbEncTimestamp(self._cfg())
        self.sub_05 = Sub05EmbEncResidualDropout(self._cfg())
        self.sub_06 = Sub06EmbDecChannelToken(self._cfg())
        self.sub_07 = Sub07EmbDecConvPos(self._cfg())
        self.sub_08 = Sub08EmbDecTimestamp(self._cfg())
        self.sub_09 = Sub09EmbDecResidualDropout(self._cfg())

        e_layers = int(self._value('e_layers', 2))
        d_layers = int(self._value('d_layers', 1))

        self.sub_10 = Sub10EncProbSparseLayer(self._cfg(), 0)
        self.sub_10_layers = nn.ModuleList([
            Sub10EncProbSparseLayer(self._cfg(), i)
            for i in range(1, e_layers)
        ])

        self.sub_11 = Sub11EncMultiscaleDownsample(self._cfg(), 0)
        self.sub_11_layers = nn.ModuleList([
            Sub11EncMultiscaleDownsample(self._cfg(), i)
            for i in range(1, max(0, e_layers - 1))
        ])

        self.sub_12 = Sub12EncNoCrossVarAttn(self._cfg())
        self.sub_13 = Sub13EncFinalNorm(self._cfg())

        self.sub_14 = Sub14DecProbSparseSelfAttn(self._cfg(), 0)
        self.sub_14_layers = nn.ModuleList([
            Sub14DecProbSparseSelfAttn(self._cfg(), i)
            for i in range(1, d_layers)
        ])

        self.sub_15 = Sub15DecProbSparseCrossAttn(self._cfg(), 0)
        self.sub_15_layers = nn.ModuleList([
            Sub15DecProbSparseCrossAttn(self._cfg(), i)
            for i in range(1, d_layers)
        ])

        self.sub_16 = Sub16DecConvFfUpdate(self._cfg(), 0)
        self.sub_16_layers = nn.ModuleList([
            Sub16DecConvFfUpdate(self._cfg(), i)
            for i in range(1, d_layers)
        ])

        self.decoder_norm = nn.LayerNorm(int(self._value('d_model', 512)))
        self.sub_17 = Sub17PostLinearHead(self._cfg())

    def _value(self, key, default=None):
        if isinstance(self.cfg, dict):
            return self.cfg.get(key, default)
        return getattr(self.cfg, key, default)

    def _cfg(self):
        if isinstance(self.cfg, dict):
            return dict(self.cfg)
        result = {}
        for key in dir(self.cfg):
            if key.startswith('_'):
                continue
            try:
                value = getattr(self.cfg, key)
            except Exception:
                continue
            if not callable(value):
                result[key] = value
        return result

    @staticmethod
    def _copy_tensor(target, source):
        with torch.no_grad():
            target.copy_(source.to(dtype=target.dtype, device=target.device))

    def _copy_param(self, module, local_name, native_name, native_sd):
        parameters = dict(module.named_parameters())
        if local_name not in parameters or native_name not in native_sd:
            return
        source = native_sd[native_name]
        target = parameters[local_name]
        if tuple(source.shape) == tuple(target.shape):
            self._copy_tensor(target, source)

    def _copy_buffer(self, module, local_name, native_name, native_sd):
        buffers = dict(module.named_buffers())
        if local_name not in buffers or native_name not in native_sd:
            return
        source = native_sd[native_name]
        target = buffers[local_name]
        if tuple(source.shape) == tuple(target.shape):
            self._copy_tensor(target, source)

    def _copy_attention(self, module, native_prefix, native_sd, local_prefix=''):
        lp = (local_prefix + '.') if local_prefix else ''
        for projection in (
            'query_projection',
            'key_projection',
            'value_projection',
            'out_projection',
        ):
            self._copy_param(
                module,
                lp + projection + '.weight',
                native_prefix + '.' + projection + '.weight',
                native_sd,
            )
            self._copy_param(
                module,
                lp + projection + '.bias',
                native_prefix + '.' + projection + '.bias',
                native_sd,
            )

    def _copy_norm(self, module, local_name, native_name, native_sd):
        lp = (local_name + '.') if local_name else ''
        self._copy_param(module, lp + 'weight', native_name + '.weight', native_sd)
        self._copy_param(module, lp + 'bias', native_name + '.bias', native_sd)

    def _copy_encoder_layer(self, module, native_prefix, native_sd):
        self._copy_attention(module, native_prefix + '.attention', native_sd, local_prefix='attention')
        for layer in ('conv1', 'conv2'):
            self._copy_param(
                module,
                layer + '.weight',
                native_prefix + '.' + layer + '.weight',
                native_sd,
            )
            self._copy_param(
                module,
                layer + '.bias',
                native_prefix + '.' + layer + '.bias',
                native_sd,
            )
        self._copy_norm(module, 'norm1', native_prefix + '.norm1', native_sd)
        self._copy_norm(module, 'norm2', native_prefix + '.norm2', native_sd)

    def _copy_decoder_layer(self, module, native_prefix, native_sd):
        self._copy_attention(module, native_prefix + '.self_attention', native_sd, local_prefix='self_attention')
        self._copy_attention(module, native_prefix + '.self_attention', native_sd, local_prefix='')
        self._copy_attention(module, native_prefix + '.cross_attention', native_sd, local_prefix='cross_attention')
        self._copy_attention(module, native_prefix + '.cross_attention', native_sd, local_prefix='')
        for layer in ('conv1', 'conv2'):
            self._copy_param(
                module,
                layer + '.weight',
                native_prefix + '.' + layer + '.weight',
                native_sd,
            )
            self._copy_param(
                module,
                layer + '.bias',
                native_prefix + '.' + layer + '.bias',
                native_sd,
            )
        self._copy_norm(module, 'norm1', native_prefix + '.norm1', native_sd)
        self._copy_norm(module, 'norm2', native_prefix + '.norm2', native_sd)
        self._copy_norm(module, 'norm3', native_prefix + '.norm3', native_sd)

    def _copy_embedding(self, module, native_prefix, native_sd):
        self._copy_param(
            module,
            'value_embedding.tokenConv.weight',
            native_prefix + '.value_embedding.tokenConv.weight',
            native_sd,
        )
        self._copy_buffer(
            module,
            'position_embedding.pe',
            native_prefix + '.position_embedding.pe',
            native_sd,
        )
        self._copy_param(
            module,
            'temporal_embedding.embed.weight',
            native_prefix + '.temporal_embedding.embed.weight',
            native_sd,
        )

    def load_from_native(self, native_sd):
        if native_sd is None:
            return self
        if hasattr(native_sd, 'state_dict'):
            native_sd = native_sd.state_dict()

        self._copy_embedding(self.sub_02, 'enc_embedding', native_sd)
        self._copy_embedding(self.sub_03, 'enc_embedding', native_sd)
        self._copy_embedding(self.sub_04, 'enc_embedding', native_sd)
        self._copy_embedding(self.sub_06, 'dec_embedding', native_sd)
        self._copy_embedding(self.sub_07, 'dec_embedding', native_sd)
        self._copy_embedding(self.sub_08, 'dec_embedding', native_sd)

        encoder_layers = [self.sub_10] + list(self.sub_10_layers)
        for index, layer in enumerate(encoder_layers):
            self._copy_encoder_layer(
                layer,
                'encoder.attn_layers.' + str(index),
                native_sd,
            )

        encoder_convs = [self.sub_11] + list(self.sub_11_layers)
        for index, layer in enumerate(encoder_convs):
            self._copy_param(
                layer,
                'downsample.downConv.weight',
                'encoder.conv_layers.' + str(index) + '.downConv.weight',
                native_sd,
            )
            self._copy_param(
                layer,
                'downsample.downConv.bias',
                'encoder.conv_layers.' + str(index) + '.downConv.bias',
                native_sd,
            )
            self._copy_norm(
                layer,
                'downsample.norm',
                'encoder.conv_layers.' + str(index) + '.norm',
                native_sd,
            )
            self._copy_buffer(
                layer,
                'downsample.norm.running_mean',
                'encoder.conv_layers.' + str(index) + '.norm.running_mean',
                native_sd,
            )
            self._copy_buffer(
                layer,
                'downsample.norm.running_var',
                'encoder.conv_layers.' + str(index) + '.norm.running_var',
                native_sd,
            )
            self._copy_buffer(
                layer,
                'downsample.norm.num_batches_tracked',
                'encoder.conv_layers.' + str(index) + '.norm.num_batches_tracked',
                native_sd,
            )

        self._copy_norm(self.sub_13, 'norm', 'encoder.norm', native_sd)

        decoder_self = [self.sub_14] + list(self.sub_14_layers)
        decoder_cross = [self.sub_15] + list(self.sub_15_layers)
        decoder_conv = [self.sub_16] + list(self.sub_16_layers)
        for index in range(len(decoder_self)):
            self._copy_decoder_layer(
                decoder_self[index],
                'decoder.layers.' + str(index),
                native_sd,
            )
            self._copy_decoder_layer(
                decoder_cross[index],
                'decoder.layers.' + str(index),
                native_sd,
            )
            self._copy_decoder_layer(
                decoder_conv[index],
                'decoder.layers.' + str(index),
                native_sd,
            )

        self._copy_norm(self.decoder_norm, '', 'decoder.norm', native_sd)
        self._copy_param(self.sub_17, 'projection.weight', 'decoder.projection.weight', native_sd)
        self._copy_param(self.sub_17, 'projection.bias', 'decoder.projection.bias', native_sd)
        return self

    @staticmethod
    def _tensor_from_mapping(value, names):
        if torch.is_tensor(value):
            return value
        if isinstance(value, dict):
            for name in names:
                candidate = value.get(name)
                if torch.is_tensor(candidate):
                    return candidate
            for candidate in value.values():
                if torch.is_tensor(candidate) and candidate.ndim == 3:
                    return candidate
        return None

    def _parse_inputs(self, args, kwargs):
        values = {}
        values.update(kwargs)

        if len(args) == 1 and isinstance(args[0], (tuple, list, dict)):
            first = args[0]
            if isinstance(first, dict):
                values = dict(first)
                values.update(kwargs)
            else:
                names = ('x_enc', 'x_mark_enc', 'x_dec', 'x_mark_dec')
                for name, value in zip(names, first):
                    values[name] = value
                values.update(kwargs)
        elif args:
            names = ('x_enc', 'x_mark_enc', 'x_dec', 'x_mark_dec')
            for name, value in zip(names, args):
                values[name] = value
            values.update(kwargs)

        x_enc = values.get('x_enc')
        if x_enc is None:
            x_enc = values.get('inputs')
        if x_enc is None:
            x_enc = values.get('x')

        x_dec = values.get('x_dec')
        if x_dec is None:
            x_dec = values.get('decoder_input')

        x_mark_enc = values.get('x_mark_enc')
        if x_mark_enc is None:
            x_mark_enc = values.get('timestamp_enc')

        x_mark_dec = values.get('x_mark_dec')
        if x_mark_dec is None:
            x_mark_dec = values.get('timestamp_dec')

        return x_enc, x_mark_enc, x_dec, x_mark_dec

    def _make_decoder_input(self, x_enc):
        if not torch.is_tensor(x_enc):
            return None
        pred_len = int(self._value('pred_len', 1))
        dec_in = int(self._value('dec_in', self._value('c_in', x_enc.size(-1))))
        return torch.zeros(
            x_enc.size(0),
            pred_len,
            dec_in,
            dtype=x_enc.dtype,
            device=x_enc.device,
        )

    def forward(self, *args, **kwargs):
        x_enc, x_mark_enc, x_dec, x_mark_dec = self._parse_inputs(args, kwargs)

        x_enc_tensor = self._tensor_from_mapping(
            x_enc,
            ('x_enc', 'value_token', 'input', 'data'),
        )
        if x_enc_tensor is None:
            raise ValueError('x_enc is required')

        if x_dec is None:
            x_dec = self._make_decoder_input(x_enc_tensor)
        x_dec_tensor = self._tensor_from_mapping(
            x_dec,
            ('x_dec', 'value_token', 'input', 'data'),
        )
        if x_dec_tensor is None:
            raise ValueError('x_dec is required')

        # Explicitly invoke every fine-grained component.
        prepared_enc = self.sub_01(x_enc)
        enc_value = self.sub_02(prepared_enc)
        enc_position = self.sub_03(prepared_enc)
        enc_temporal = self.sub_04(x_mark_enc)
        enc_embedding = self.sub_05(
            enc_value,
            enc_position,
            enc_temporal,
        )

        prepared_dec = self.sub_01(x_dec)
        dec_value = self.sub_06(prepared_dec)
        dec_position = self.sub_07(prepared_dec)
        dec_temporal = self.sub_08(x_mark_dec)
        dec_embedding = self.sub_09(
            dec_value,
            dec_position,
            dec_temporal,
        )

        enc_output = enc_embedding
        for index, layer in enumerate([self.sub_10] + list(self.sub_10_layers)):
            enc_output = layer(enc_output)
            if index < len([self.sub_11] + list(self.sub_11_layers)):
                downsample = ([self.sub_11] + list(self.sub_11_layers))[index]
                enc_output = downsample(enc_output)

        enc_output = self.sub_12(enc_output)
        enc_output = self.sub_13(enc_output)

        dec_output = dec_embedding
        self_layers = [self.sub_14] + list(self.sub_14_layers)
        cross_layers = [self.sub_15] + list(self.sub_15_layers)
        conv_layers = [self.sub_16] + list(self.sub_16_layers)
        for index in range(len(self_layers)):
            dec_output = self_layers[index](dec_output)
            dec_output = cross_layers[index](dec_output, enc_output)
            dec_output = conv_layers[index](dec_output)

        dec_output = self.decoder_norm(dec_output)
        return self.sub_17(dec_output)
