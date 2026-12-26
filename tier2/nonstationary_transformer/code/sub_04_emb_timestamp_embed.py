import torch
import torch.nn as nn


class _FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        weights = torch.zeros(c_in, d_model).float()
        weights.requires_grad = False
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(torch.log(torch.tensor(10000.0)) / d_model)
        ).exp()
        weights[:, 0::2] = torch.sin(position * div_term)
        weights[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(weights, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class _TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="fixed", freq="h"):
        super().__init__()
        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13
        embedding = _FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embed = embedding(minute_size, d_model)
        self.hour_embed = embedding(hour_size, d_model)
        self.weekday_embed = embedding(weekday_size, d_model)
        self.day_embed = embedding(day_size, d_model)
        self.month_embed = embedding(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = (
            self.minute_embed(x[:, :, 4])
            if hasattr(self, "minute_embed")
            else 0.0
        )
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x


class _TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, freq="h"):
        super().__init__()
        frequency_map = {
            "h": 4,
            "t": 5,
            "s": 6,
            "m": 1,
            "a": 1,
            "w": 2,
            "d": 3,
            "b": 3,
        }
        self.embed = nn.Linear(frequency_map[freq], d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class TimestampEmbedding(nn.Module):
    """Owns independent encoder and decoder temporal embedding modules."""

    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super().__init__()
        self.embed_type = embed_type
        self.freq = freq
        self.encoder_temporal = self._make_embedding(d_model, embed_type, freq)
        self.decoder_temporal = self._make_embedding(d_model, embed_type, freq)

    @staticmethod
    def _make_embedding(d_model, embed_type, freq):
        if embed_type == "timeF":
            return _TimeFeatureEmbedding(d_model=d_model, freq=freq)
        return _TemporalEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq
        )

    def forward(self, x_mark, branch="encoder"):
        if x_mark is None:
            return {"temporal": None}
        module = (
            self.encoder_temporal
            if branch == "encoder"
            else self.decoder_temporal
        )
        return {"temporal": module(x_mark)}

    @torch.no_grad()
    def load_native(self, native_sd):
        consumed = set()
        for branch, native_prefix in (
            ("encoder", "enc_embedding.temporal_embedding"),
            ("decoder", "dec_embedding.temporal_embedding"),
        ):
            module = getattr(self, f"{branch}_temporal")
            if self.embed_type == "timeF":
                mapping = {"embed.weight": f"{native_prefix}.embed.weight"}
            else:
                mapping = {
                    "hour_embed.weight": f"{native_prefix}.hour_embed.weight",
                    "weekday_embed.weight": f"{native_prefix}.weekday_embed.weight",
                    "day_embed.weight": f"{native_prefix}.day_embed.weight",
                    "month_embed.weight": f"{native_prefix}.month_embed.weight",
                }
                if self.freq == "t":
                    mapping["minute_embed.weight"] = (
                        f"{native_prefix}.minute_embed.weight"
                    )
            for local_name, native_name in mapping.items():
                if native_name not in native_sd:
                    raise KeyError(f"Missing native tensor: {native_name}")
                module_name, tensor_name = local_name.rsplit(".", 1)
                target_module = getattr(module, module_name)
                getattr(target_module, tensor_name).copy_(native_sd[native_name])
                consumed.add(native_name)
        return consumed
