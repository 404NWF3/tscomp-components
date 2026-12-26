import torch
import torch.nn as nn


class InceptionBlockV1(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_kernels: int = 6,
        init_weight: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels
        kernels = []
        for index in range(self.num_kernels):
            kernels.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * index + 1,
                    padding=index,
                )
            )
        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out', nonlinearity='relu'
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = []
        for kernel in self.kernels:
            result.append(kernel(x))
        return torch.stack(result, dim=-1).mean(-1)


class TimesNetInceptionLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_kernels: int):
        super().__init__()
        self.conv = nn.Sequential(
            InceptionBlockV1(
                d_model, d_ff, num_kernels=num_kernels
            ),
            nn.GELU(),
            InceptionBlockV1(
                d_ff, d_model, num_kernels=num_kernels
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TimesNetInception2D(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_kernels: int = 6,
        e_layers: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList([
            TimesNetInceptionLayer(d_model, d_ff, num_kernels)
            for _ in range(e_layers)
        ])

    def forward(self, x: torch.Tensor, layer_index: int) -> torch.Tensor:
        return self.layers[layer_index](x)

    def flatten_back(self, x: torch.Tensor) -> torch.Tensor:
        """Unfold the 2-D convolution output in native TimesNet order.

        The convolution output is ``(B, d_model, period, period_fold)``.
        Native TimesNet changes this to ``(B, period, period_fold,
        d_model)`` before flattening, rather than producing
        ``(B, period_fold, period, d_model)``.
        """
        batch_size = x.shape[0]
        return x.permute(0, 2, 3, 1).reshape(
            batch_size, -1, self.d_model
        )

    def load_native(self, native_sd):
        for layer_index, layer in enumerate(self.layers):
            for block_index in (0, 2):
                block = layer.conv[block_index]
                for kernel_index, kernel in enumerate(block.kernels):
                    prefix = (
                        'model.' + str(layer_index) + '.conv.'
                        + str(block_index) + '.kernels.' + str(kernel_index)
                    )
                    with torch.no_grad():
                        kernel.weight.copy_(native_sd[prefix + '.weight'])
                        kernel.bias.copy_(native_sd[prefix + '.bias'])
