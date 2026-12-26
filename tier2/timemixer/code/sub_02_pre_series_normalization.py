import torch
import torch.nn as nn


class Normalize(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=False, subtract_last=False, non_norm=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x

    def forward(self, x, mode):
        if mode == 'norm':
            self._get_statistics(x)
            return self._normalize(x)
        if mode == 'denorm':
            return self._denormalize(x)
        raise NotImplementedError


class MultiScaleSeriesNormalizationComponent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        non_norm = cfg.use_norm == 0
        self.normalize_layers = nn.ModuleList([
            Normalize(cfg.enc_in, affine=True, non_norm=non_norm)
            for _ in range(cfg.down_sampling_layers + 1)
        ])

    def forward(self, x_scales, mode='norm'):
        if mode != 'norm':
            raise ValueError('This component exposes normalization state separately.')
        outputs = []
        states = []
        for normalize, x in zip(self.normalize_layers, x_scales):
            outputs.append(normalize(x, 'norm'))
            states.append({
                'mean': getattr(normalize, 'mean', None),
                'stdev': getattr(normalize, 'stdev', None),
                'affine_weight': normalize.affine_weight,
                'affine_bias': normalize.affine_bias,
                'non_norm': normalize.non_norm,
            })
        return outputs, {'scales': states}
