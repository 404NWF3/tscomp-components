import torch
import torch.nn as nn


class _TokenProjection(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class ChannelDependentTokenProjection(nn.Module):
    """Owns the independent encoder and decoder token projections."""

    def __init__(self, enc_in, dec_in, d_model):
        super().__init__()
        self.encoder_projection = _TokenProjection(enc_in, d_model)
        self.decoder_projection = _TokenProjection(dec_in, d_model)

    def forward(self, x, branch="encoder"):
        if branch == "encoder":
            return self.encoder_projection(x)
        if branch == "decoder":
            return self.decoder_projection(x)
        raise ValueError(f"Unknown embedding branch: {branch}")

    @torch.no_grad()
    def load_native(self, native_sd):
        mapping = {
            "encoder_projection.token_conv.weight": (
                "enc_embedding.value_embedding.tokenConv.weight"
            ),
            "decoder_projection.token_conv.weight": (
                "dec_embedding.value_embedding.tokenConv.weight"
            ),
        }
        consumed = set()
        for local_name, native_name in mapping.items():
            if native_name not in native_sd:
                raise KeyError(f"Missing native tensor: {native_name}")

            module_name, tensor_name = local_name.rsplit(".", 1)
            module = self
            for part in module_name.split("."):
                module = getattr(module, part)
            getattr(module, tensor_name).copy_(native_sd[native_name])
            consumed.add(native_name)
        return consumed
