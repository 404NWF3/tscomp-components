from collections.abc import Mapping

import torch
import torch.nn as nn


class JointChannelConvTokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular',
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.tokenConv.weight,
            mode='fan_in',
            nonlinearity='leaky_relu',
        )

    @staticmethod
    def _extract_value_embedding(x):
        """Resolve the value-embedding tensor from tensor or mapping inputs.

        ``ForecastPreprocessInitializer`` returns a mapping containing
        ``seasonal_init`` and ``trend_init``.  The assembled model passes that
        mapping directly to the value-embedding module, so the embedding
        module must select the seasonal component before applying the
        convolution.
        """
        if torch.is_tensor(x):
            return x

        if not isinstance(x, Mapping):
            raise TypeError(
                'value embedding input must be a torch.Tensor or a mapping '
                f'containing one, but got {type(x).__name__}'
            )

        # The preprocessing output uses seasonal_init as the encoder/decoder
        # value sequence.  Prefer this key over the auxiliary tensors in the
        # same mapping.
        for key in (
            'seasonal_init',
            'x_enc',
            'encoder_input',
            'encoder_x',
            'value_embedding',
            'values',
        ):
            value = x.get(key)
            if torch.is_tensor(value):
                return value

        # Support nested wrappers while retaining the same key priority.
        for value in x.values():
            if isinstance(value, Mapping):
                try:
                    return JointChannelConvTokenEmbedding._extract_value_embedding(
                        value
                    )
                except TypeError:
                    pass

        # A mapping with exactly one tensor is unambiguous.
        tensor_values = [value for value in x.values() if torch.is_tensor(value)]
        if len(tensor_values) == 1:
            return tensor_values[0]

        raise TypeError(
            'Could not resolve the value embedding from mapping keys: '
            + ', '.join(map(str, x.keys()))
        )

    def forward(self, x):
        x = self._extract_value_embedding(x)
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
