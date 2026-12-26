from collections.abc import Mapping

import torch
import torch.nn as nn


class MovingAverageSeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2
        self.avg_pool = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, self.padding, 1)
        end = x[:, -1:, :].repeat(1, self.padding, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        moving_mean = self.avg_pool(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        return x - moving_mean, moving_mean


class ForecastPreprocessInitializer(nn.Module):
    def __init__(self, pred_len: int, label_len: int, moving_avg: int):
        super().__init__()
        self.pred_len = pred_len
        self.label_len = label_len
        self.decomposition = MovingAverageSeriesDecomposition(moving_avg)

    @staticmethod
    def _extract_x_enc(x_enc):
        """Resolve the encoder tensor from tensor or mapping-style model inputs."""
        if torch.is_tensor(x_enc):
            return x_enc

        if not isinstance(x_enc, Mapping):
            raise TypeError(
                'x_enc must be a torch.Tensor or a mapping containing one, '
                f'but got {type(x_enc).__name__}'
            )

        # Prefer the conventional FEDformer key at the current level.
        for key in ('x_enc', 'encoder_input', 'encoder_x', 'inputs'):
            value = x_enc.get(key)
            if torch.is_tensor(value):
                return value

        # Support wrappers that place the actual model inputs in a nested
        # mapping while retaining the conventional key names.
        for value in x_enc.values():
            if isinstance(value, Mapping):
                try:
                    return ForecastPreprocessInitializer._extract_x_enc(value)
                except TypeError:
                    pass

        # As a final fallback, accept an unambiguous tensor-valued mapping.
        tensor_values = [value for value in x_enc.values() if torch.is_tensor(value)]
        if len(tensor_values) == 1:
            return tensor_values[0]

        raise TypeError(
            'Could not resolve x_enc from mapping keys: '
            + ', '.join(map(str, x_enc.keys()))
        )

    def forward(self, x_enc):
        x_enc = self._extract_x_enc(x_enc)
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        seasonal, trend = self.decomposition(x_enc)
        trend_init = torch.cat([trend[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.nn.functional.pad(
            seasonal[:, -self.label_len:, :],
            (0, 0, 0, self.pred_len),
        )
        return {
            'mean': mean,
            'seasonal_init': seasonal_init,
            'trend_init': trend_init,
        }
