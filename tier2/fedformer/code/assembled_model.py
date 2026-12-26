from collections.abc import Mapping

import torch
import torch.nn as nn

import sub_01_pre_moving_average_series_decomposition as sub_01_pre_moving_average_series_decomposition
import sub_02_emb_joint_channel_conv_embedding as sub_02_emb_joint_channel_conv_embedding
import sub_03_emb_circular_conv_pos_tokenization as sub_03_emb_circular_conv_pos_tokenization
import sub_04_enc_fourier_encoder_attention as sub_04_enc_fourier_encoder_attention
import sub_05_dec_fourier_decoder_self_attention as sub_05_dec_fourier_decoder_self_attention
import sub_06_dec_fourier_decoder_cross_attention as sub_06_dec_fourier_decoder_cross_attention
import sub_07_dec_progressive_trend_seasonal_decoder as sub_07_dec_progressive_trend_seasonal_decoder
import sub_08_post_decoder_linear_projection as sub_08_post_decoder_linear_projection
import sub_09_post_trend_seasonal_output_reconstruction as sub_09_post_trend_seasonal_output_reconstruction


class _EmbeddingModules(nn.Module):
    def __init__(self, value_embedding, position_embedding, temporal_embedding):
        super().__init__()
        self.value_embedding = value_embedding
        self.position_embedding = position_embedding
        self.temporal_embedding = temporal_embedding


class AssembledFineModel(nn.Module):
    def __init__(self, config=None, **kwargs):
        super().__init__()

        values = {}
        if isinstance(config, Mapping):
            values.update(config)
        elif config is not None:
            values.update(vars(config))
        values.update(kwargs)

        def cfg(name, default):
            value = values.get(name, default)
            return default if value is None else value

        self.seq_len = int(cfg('seq_len', 96))
        self.label_len = int(cfg('label_len', 48))
        self.pred_len = int(cfg('pred_len', 24))
        self.e_layers = int(cfg('e_layers', 2))
        self.d_layers = int(cfg('d_layers', 1))
        self.d_model = int(cfg('d_model', 512))
        self.d_ff = int(cfg('d_ff', 2048))
        self.n_heads = int(cfg('n_heads', 8))
        self.c_in = int(cfg('c_in', cfg('enc_in', 7)))
        self.c_out = int(cfg('c_out', 7))
        self.dec_in = int(cfg('dec_in', self.c_out))
        self.moving_avg = int(cfg('moving_avg', 25))
        self.dropout = float(cfg('dropout', 0.05))
        self.activation = cfg('activation', 'gelu')
        self.e_activation = cfg('activation', 'gelu')
        self.freq = cfg('freq', 'h')
        self.modes = int(cfg('modes', 32))
        self.mode_select_method = cfg('mode_select_method', 'random')
        self.correlation_activation = cfg('correlation_activation', 'tanh')
        self.max_len = int(cfg('max_len', 5000))

        self.sub_01 = sub_01_pre_moving_average_series_decomposition.ForecastPreprocessInitializer(
            pred_len=self.pred_len,
            label_len=self.label_len,
            moving_avg=self.moving_avg,
        )
        self.sub_09 = sub_09_post_trend_seasonal_output_reconstruction.TrendSeasonalOutputReconstructor(
            pred_len=self.pred_len
        )

        enc_value_embedding = sub_02_emb_joint_channel_conv_embedding.JointChannelConvTokenEmbedding(
            c_in=self.c_in,
            d_model=self.d_model,
        )
        dec_value_embedding = sub_02_emb_joint_channel_conv_embedding.JointChannelConvTokenEmbedding(
            c_in=self.dec_in,
            d_model=self.d_model,
        )

        enc_position_embedding = sub_03_emb_circular_conv_pos_tokenization.PositionalEmbedding(
            d_model=self.d_model,
            max_len=self.max_len,
        )
        dec_position_embedding = sub_03_emb_circular_conv_pos_tokenization.PositionalEmbedding(
            d_model=self.d_model,
            max_len=self.max_len,
        )
        enc_temporal_embedding = sub_03_emb_circular_conv_pos_tokenization.TimeFeatureEmbedding(
            d_model=self.d_model,
            freq=self.freq,
        )
        dec_temporal_embedding = sub_03_emb_circular_conv_pos_tokenization.TimeFeatureEmbedding(
            d_model=self.d_model,
            freq=self.freq,
        )

        self.enc_embedding = _EmbeddingModules(
            enc_value_embedding,
            enc_position_embedding,
            enc_temporal_embedding,
        )
        self.dec_embedding = _EmbeddingModules(
            dec_value_embedding,
            dec_position_embedding,
            dec_temporal_embedding,
        )

        self._tokenizer = sub_03_emb_circular_conv_pos_tokenization.CircularConvTokenizationAdapter(
            encoder_position_embedding=self.enc_embedding.position_embedding,
            decoder_position_embedding=self.dec_embedding.position_embedding,
            encoder_temporal_embedding=self.enc_embedding.temporal_embedding,
            decoder_temporal_embedding=self.dec_embedding.temporal_embedding,
            dropout=self.dropout,
        )

        # Construct shared frequency blocks in exact native FEDformer order so np.random.seed(42) matches 100%
        encoder_self_att = sub_04_enc_fourier_encoder_attention.FourierBlock(
            in_channels=self.d_model,
            out_channels=self.d_model,
            n_heads=self.n_heads,
            seq_len=self.seq_len,
            modes=self.modes,
            mode_select_method=self.mode_select_method,
        )
        decoder_self_att = sub_05_dec_fourier_decoder_self_attention.FourierBlock(
            in_channels=self.d_model,
            out_channels=self.d_model,
            n_heads=self.n_heads,
            seq_len=self.seq_len // 2 + self.pred_len,
            modes=self.modes,
            mode_select_method=self.mode_select_method,
        )
        decoder_cross_att = sub_06_dec_fourier_decoder_cross_attention.FourierCrossAttention(
            in_channels=self.d_model,
            out_channels=self.d_model,
            seq_len_q=self.seq_len // 2 + self.pred_len,
            seq_len_kv=self.seq_len,
            modes=self.modes,
            mode_select_method=self.mode_select_method,
            activation=self.correlation_activation,
            num_heads=self.n_heads,
        )

        encoder_layers = [
            sub_04_enc_fourier_encoder_attention.EncoderLayer(
                attention=sub_04_enc_fourier_encoder_attention.AutoCorrelationLayer(
                    correlation=encoder_self_att,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                ),
                d_model=self.d_model,
                d_ff=self.d_ff,
                moving_avg=self.moving_avg,
                dropout=self.dropout,
                activation=self.e_activation,
            )
            for _ in range(self.e_layers)
        ]
        self.encoder = sub_04_enc_fourier_encoder_attention.Encoder(
            attn_layers=encoder_layers,
            norm_layer=sub_04_enc_fourier_encoder_attention.MyLayerNorm(self.d_model),
        )

        self_attentions = [
            sub_05_dec_fourier_decoder_self_attention.FourierDecoderSelfAttentionBlock(
                correlation=decoder_self_att,
                d_model=self.d_model,
                n_heads=self.n_heads,
            )
            for _ in range(self.d_layers)
        ]
        cross_attentions = [
            sub_06_dec_fourier_decoder_cross_attention.FourierDecoderCrossAttentionBlock(
                correlation=decoder_cross_att,
                d_model=self.d_model,
                n_heads=self.n_heads,
            )
            for _ in range(self.d_layers)
        ]

        self.decoder = sub_07_dec_progressive_trend_seasonal_decoder.ProgressiveTrendSeasonalDecoder(
            d_model=self.d_model,
            d_ff=self.d_ff,
            d_layers=self.d_layers,
            dropout=self.dropout,
            activation=self.activation,
            self_attentions=self_attentions,
            cross_attentions=cross_attentions,
            c_out=self.c_out,
            moving_avg=self.moving_avg,
        )
        self.decoder.projection = sub_08_post_decoder_linear_projection.DecoderLinearProjectionHead(
            d_model=self.d_model,
            c_out=self.c_out,
        )

    @property
    def sub_02(self):
        return self.enc_embedding.value_embedding

    @property
    def sub_03(self):
        return self._tokenizer

    @property
    def sub_04(self):
        return self.encoder

    @property
    def sub_05(self):
        return self.decoder.layers[0].self_attention

    @property
    def sub_06(self):
        return self.decoder.layers[0].cross_attention

    @property
    def sub_07(self):
        return self.decoder

    @property
    def sub_08(self):
        return self.decoder.projection

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if isinstance(x_enc, dict):
            inputs = x_enc
            x_enc = inputs['x_enc']
            x_mark_enc = inputs.get('x_mark_enc')
            x_dec = inputs.get('x_dec')
            x_mark_dec = inputs.get('x_mark_dec')
        preprocess = self.sub_01(x_enc)
        seasonal_init = preprocess['seasonal_init']
        trend_init = preprocess['trend_init']

        if seasonal_init.shape[-1] != self.dec_in:
            padded_seasonal = seasonal_init.new_zeros(
                seasonal_init.shape[0],
                seasonal_init.shape[1],
                self.dec_in,
            )
            copy_len = min(self.label_len, seasonal_init.shape[1])
            padded_seasonal[:, -copy_len:, :self.c_in] = seasonal_init[:, -copy_len:, :]
            seasonal_init = padded_seasonal

        enc_value = self.sub_02(x_enc)
        enc_out = self.sub_03(enc_value, x_mark_enc, role='encoder')
        enc_out, _ = self.sub_04(enc_out)

        dec_value = self.dec_embedding.value_embedding(seasonal_init)
        dec_out = self.sub_03(dec_value, x_mark_dec, role='decoder')
        seasonal_hidden, trend_part = self.sub_07(dec_out, enc_out, trend_init)

        seasonal_part = self.sub_08(seasonal_hidden)
        reconstructed = self.sub_09(seasonal_part, trend_part)
        return reconstructed['forecast_slice']

    @staticmethod
    def _module_by_path(root, path):
        current = root
        for part in path.split('.'):
            current = getattr(current, part)
        return current

    def load_from_native(self, native_sd: dict[str, torch.Tensor]) -> None:
        own_sd = self.state_dict()

        for name, native_tensor in native_sd.items():
            if name not in own_sd:
                continue
            own_tensor = own_sd[name]
            if own_tensor.shape != native_tensor.shape:
                if name.endswith('position_embedding.pe'):
                    owner = self._module_by_path(self, name.rsplit('.', 1)[0])
                    owner.pe = native_tensor.detach().clone()
                    continue
                raise ValueError(
                    'Shape mismatch for {0}: native={1}, generated={2}'.format(
                        name,
                        tuple(native_tensor.shape),
                        tuple(own_tensor.shape),
                    )
                )
            with torch.no_grad():
                own_tensor.copy_(native_tensor)

        required = [
            'enc_embedding.value_embedding.tokenConv.weight',
            'enc_embedding.position_embedding.pe',
            'enc_embedding.temporal_embedding.embed.weight',
            'dec_embedding.value_embedding.tokenConv.weight',
            'dec_embedding.position_embedding.pe',
            'dec_embedding.temporal_embedding.embed.weight',
            'encoder.norm.layernorm.weight',
            'encoder.norm.layernorm.bias',
            'decoder.norm.layernorm.weight',
            'decoder.norm.layernorm.bias',
            'decoder.projection.weight',
            'decoder.projection.bias',
        ]
        missing = [name for name in required if name not in own_sd]
        if missing:
            raise KeyError('Generated state_dict is missing: {}'.format(missing))
