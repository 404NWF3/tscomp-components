import torch
import torch.nn as nn


class _Projector(nn.Module):
    def __init__(self, enc_in, seq_len, hidden_dims, hidden_layers, output_dim, kernel_size=3):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.series_conv = nn.Conv1d(
            in_channels=seq_len,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        layers = [nn.Linear(2 * enc_in, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU()]
        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def forward(self, x, stats):
        # The native series_conv consumes the raw encoder sequence in
        # [batch, time, channel] layout.  For Conv1d the time dimension is
        # therefore treated as the channel dimension, as required by the
        # native series_conv.weight shape [1, seq_len, 3].
        x = self.series_conv(x)
        x = torch.cat([x, stats], dim=1)
        x = x.view(x.shape[0], -1)
        return self.backbone(x)


class DestationaryFactorLearner(nn.Module):
    def __init__(self, enc_in, seq_len, hidden_dims, hidden_layers):
        super().__init__()
        self.tau_learner = _Projector(
            enc_in=enc_in,
            seq_len=seq_len,
            hidden_dims=hidden_dims,
            hidden_layers=hidden_layers,
            output_dim=1,
        )
        self.delta_learner = _Projector(
            enc_in=enc_in,
            seq_len=seq_len,
            hidden_dims=hidden_dims,
            hidden_layers=hidden_layers,
            output_dim=seq_len,
        )

    def forward(self, x_raw, stats):
        # The native DSWF learners consume the raw encoder sequence.  The
        # mean/std statistics are supplied separately to their respective
        # projectors; the input sequence is not normalized a second time.
        tau = self.tau_learner(x_raw, stats["std"])
        tau = tau.exp()
        delta = self.delta_learner(x_raw, stats["mean"])
        return {"tau": tau, "delta": delta}

    @torch.no_grad()
    def load_native(self, native_sd):
        consumed = set()
        for learner_name in ("tau_learner", "delta_learner"):
            learner = getattr(self, learner_name)
            mapping = {
                f"{learner_name}.series_conv.weight": (
                    f"{learner_name}.series_conv.weight"
                ),
            }
            for index, module in enumerate(learner.backbone):
                if isinstance(module, nn.Linear):
                    mapping[
                        f"{learner_name}.backbone.{index}.weight"
                    ] = f"{learner_name}.backbone.{index}.weight"
                    if module.bias is not None:
                        mapping[
                            f"{learner_name}.backbone.{index}.bias"
                        ] = f"{learner_name}.backbone.{index}.bias"

            for local_name, native_name in mapping.items():
                if native_name not in native_sd:
                    raise KeyError(f"Missing native tensor: {native_name}")
                self._copy_tensor(local_name, native_sd[native_name])
                consumed.add(native_name)
        return consumed

    def _copy_tensor(self, local_name, value):
        module_name, tensor_name = local_name.rsplit(".", 1)
        module = self
        if module_name:
            for part in module_name.split("."):
                module = getattr(module, part)
        getattr(module, tensor_name).copy_(value)
