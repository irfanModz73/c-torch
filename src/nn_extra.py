"""Layer tambahan c-torch — CPU friendly."""
import numpy as np

from .tensor import Tensor, _data
from .nn import (Module, Parameter, ModuleList, Linear, Dropout, LayerNorm,
                 MultiheadAttention, TransformerEncoderLayer)


class Conv1d(Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, bias=True):
        super().__init__()
        self.k, self.s, self.p = k, stride, padding
        lim = 1 / np.sqrt(in_c * k)
        self.weight = Parameter(np.random.uniform(-lim, lim, (out_c, in_c, k)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_c, dtype=np.float32)) if bias else None

    def forward(self, x):
        from .functional import conv1d
        return conv1d(x, self.weight, self.bias, self.s, self.p)


class Conv3d(Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, bias=True):
        super().__init__()
        self.k, self.s, self.p = k, stride, padding
        lim = 1 / np.sqrt(in_c * k ** 3)
        self.weight = Parameter(np.random.uniform(-lim, lim, (out_c, in_c, k, k, k)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_c, dtype=np.float32)) if bias else None

    def forward(self, x):
        from .functional import conv3d
        return conv3d(x, self.weight, self.bias, self.s, self.p)


class ConvTranspose2d(Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, output_padding=0, bias=True):
        super().__init__()
        self.k, self.s, self.p, self.op = k, stride, padding, output_padding
        lim = 1 / np.sqrt(in_c * k * k)
        self.weight = Parameter(np.random.uniform(-lim, lim, (in_c, out_c, k, k)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_c, dtype=np.float32)) if bias else None

    def forward(self, x):
        from .functional import conv_transpose2d
        return conv_transpose2d(x, self.weight, self.bias, self.s, self.p, self.op)


class MaxPool1d(Module):
    def __init__(self, k=2, stride=None):
        super().__init__()
        self.k, self.s = k, stride

    def forward(self, x):
        from .functional import max_pool1d
        return max_pool1d(x, self.k, self.s)


class AvgPool1d(Module):
    def __init__(self, k=2, stride=None):
        super().__init__()
        self.k, self.s = k, stride

    def forward(self, x):
        from .functional import avg_pool1d
        return avg_pool1d(x, self.k, self.s)


class MaxPool3d(Module):
    def __init__(self, k=2, stride=None):
        super().__init__()
        self.k, self.s = k, stride

    def forward(self, x):
        from .functional import max_pool3d
        return max_pool3d(x, self.k, self.s)


class AvgPool3d(Module):
    def __init__(self, k=2, stride=None):
        super().__init__()
        self.k, self.s = k, stride

    def forward(self, x):
        from .functional import avg_pool3d
        return avg_pool3d(x, self.k, self.s)


class AdaptiveAvgPool2d(Module):
    def __init__(self, size):
        super().__init__()
        self.size = size if isinstance(size, tuple) else (size, size)

    def forward(self, x):
        from .functional import adaptive_avg_pool2d
        return adaptive_avg_pool2d(x, self.size)


class AdaptiveMaxPool2d(Module):
    def __init__(self, size):
        super().__init__()
        self.size = size if isinstance(size, tuple) else (size, size)

    def forward(self, x):
        from .functional import adaptive_max_pool2d
        return adaptive_max_pool2d(x, self.size)


class LPPool2d(Module):
    def __init__(self, norm_type=2.0, k=2, stride=None):
        super().__init__()
        self.n, self.k, self.s = norm_type, k, stride

    def forward(self, x):
        from .functional import lp_pool2d
        return lp_pool2d(x, self.n, self.k, self.s)


class BatchNorm2d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.c = num_features
        self.weight = Parameter(np.ones(num_features, dtype=np.float32))
        self.bias = Parameter(np.zeros(num_features, dtype=np.float32))
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)
        self.eps, self.momentum = eps, momentum

    def forward(self, x):
        if self.training:
            mean = x.mean(axis=(0, 2, 3), keepdims=True)
            dev = x - mean
            var = (dev ** 2).mean(axis=(0, 2, 3), keepdims=True)
            self.running_mean = self.momentum * mean.data.reshape(-1) + \
                (1 - self.momentum) * self.running_mean
            self.running_var = self.momentum * var.data.reshape(-1) + \
                (1 - self.momentum) * self.running_var
        else:
            mean = Tensor(self.running_mean.reshape(1, -1, 1, 1))
            var = Tensor(self.running_var.reshape(1, -1, 1, 1))
            dev = x - mean
        xh = dev / ((var + self.eps) ** 0.5)
        return xh * self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1)


class BatchNorm3d(BatchNorm2d):
    def forward(self, x):
        if self.training:
            mean = x.mean(axis=(0, 2, 3, 4), keepdims=True)
            dev = x - mean
            var = (dev ** 2).mean(axis=(0, 2, 3, 4), keepdims=True)
            self.running_mean = self.momentum * mean.data.reshape(-1) + \
                (1 - self.momentum) * self.running_mean
            self.running_var = self.momentum * var.data.reshape(-1) + \
                (1 - self.momentum) * self.running_var
        else:
            mean = Tensor(self.running_mean.reshape(1, -1, 1, 1, 1))
            var = Tensor(self.running_var.reshape(1, -1, 1, 1, 1))
            dev = x - mean
        xh = dev / ((var + self.eps) ** 0.5)
        return xh * self.weight.reshape(1, -1, 1, 1, 1) + self.bias.reshape(1, -1, 1, 1, 1)


class InstanceNorm1d(Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.c, self.eps = c, eps
        self.weight = Parameter(np.ones(c, dtype=np.float32))
        self.bias = Parameter(np.zeros(c, dtype=np.float32))

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        xh = (x - mean) / ((var + self.eps) ** 0.5)
        return xh * self.weight.reshape(1, -1, 1) + self.bias.reshape(1, -1, 1)


class InstanceNorm3d(Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.c, self.eps = c, eps
        self.weight = Parameter(np.ones(c, dtype=np.float32))
        self.bias = Parameter(np.zeros(c, dtype=np.float32))

    def forward(self, x):
        mean = x.mean(axis=(2, 3, 4), keepdims=True)
        var = ((x - mean) ** 2).mean(axis=(2, 3, 4), keepdims=True)
        xh = (x - mean) / ((var + self.eps) ** 0.5)
        return xh * self.weight.reshape(1, -1, 1, 1, 1) + self.bias.reshape(1, -1, 1, 1, 1)


class LocalResponseNorm(Module):
    def __init__(self, size=3, alpha=1e-4, beta=0.75, k=1.0):
        super().__init__()
        self.size, self.alpha, self.beta, self.k = size, alpha, beta, k

    def forward(self, x):
        from .functional import local_response_norm
        return local_response_norm(x, self.size, self.alpha, self.beta, self.k)


class PixelShuffle(Module):
    def __init__(self, r):
        super().__init__()
        self.r = r

    def forward(self, x):
        from .functional import pixel_shuffle
        return pixel_shuffle(x, self.r)


class PixelUnshuffle(Module):
    def __init__(self, r):
        super().__init__()
        self.r = r

    def forward(self, x):
        from .functional import pixel_unshuffle
        return pixel_unshuffle(x, self.r)


class Upsample(Module):
    def __init__(self, size=None, scale_factor=None, mode="nearest"):
        super().__init__()
        self.size, self.sf, self.mode = size, scale_factor, mode

    def forward(self, x):
        from .functional import interpolate
        return interpolate(x, self.size, self.sf, self.mode)


class Unflatten(Module):
    def __init__(self, dim, unflattened_size):
        super().__init__()
        self.dim, self.sz = dim, unflattened_size

    def forward(self, x):
        shape = list(x.shape)
        shape[self.dim:self.dim + 1] = list(self.sz)
        return x.reshape(*shape)


class ConstantPad2d(Module):
    def __init__(self, padding, value=0.0):
        super().__init__()
        self.p, self.v = padding, value

    def forward(self, x):
        from .functional import pad
        return pad(x, self.p, self.v)


class ZeroPad2d(ConstantPad2d):
    def __init__(self, padding):
        super().__init__(padding, 0.0)


class TransformerDecoderLayer(Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.self_attn = MultiheadAttention(d_model, nhead)
        self.drop1 = Dropout(dropout)
        self.ln2 = LayerNorm(d_model)
        self.cross_attn = MultiheadAttention(d_model, nhead)
        self.drop2 = Dropout(dropout)
        self.ln3 = LayerNorm(d_model)
        self.fc1 = Linear(d_model, dim_feedforward)
        self.fc2 = Linear(dim_feedforward, d_model)
        self.drop3 = Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        x = x + self.drop1(self.self_attn(self.ln1(x), tgt_mask))
        x = x + self.drop2(self.cross_attn(self.ln2(x), memory_mask))
        h = self.fc2(self.drop3(self.fc1(self.ln3(x)).relu()))
        return x + self.drop3(h)


class TransformerDecoder(Module):
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = [layer() for _ in range(num_layers)]

    def forward(self, x, memory):
        for l in self.layers:
            x = l(x, memory)
        return x


class Transformer(Module):
    def __init__(self, d_model, nhead, num_encoder_layers=2, num_decoder_layers=2,
                 dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.encoder = ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        self.decoder = TransformerDecoder(
            lambda: TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_decoder_layers)

    def forward(self, src, tgt):
        memory = src
        for l in self.encoder:
            memory = l(memory)
        return self.decoder(tgt, memory)
