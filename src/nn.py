"""Module & layer c-torch (API ala torch.nn)."""
import numpy as np

from .tensor import Tensor, embedding, _data, slice_last, cat
from . import functional as F

functional = F   # alias ala torch.nn.functional


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)

    def __repr__(self):
        return f"c_torch.nn.Parameter({self.data.tolist()})"


class Module:
    def __init__(self):
        self.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def parameters(self):
        out = []
        for v in self.__dict__.values():
            if isinstance(v, Parameter):
                out.append(v)
            elif isinstance(v, Module):
                out += v.parameters()
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, Module):
                        out += x.parameters()
                    elif isinstance(x, Parameter):
                        out.append(x)
        return out

    def train(self, mode=True):
        self.training = mode
        for v in self.__dict__.values():
            if isinstance(v, Module):
                v.train(mode)
        return self

    def eval(self):
        return self.train(False)


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.weight = Parameter(np.random.uniform(-limit, limit,
                                                  (in_features, out_features)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_features, dtype=np.float32)) if bias else None

    def forward(self, x):
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self):
        return f"Linear(in={self.weight.shape[0]}, out={self.weight.shape[1]})"


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Flatten(Module):
    def __init__(self, start=1):
        super().__init__()
        self.start = start

    def forward(self, x):
        return x.flatten(self.start)


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __repr__(self):
        return "Sequential(" + ", ".join(repr(l) for l in self.layers) + ")"


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim).astype(np.float32) * 0.01)

    def forward(self, indices):
        return embedding(indices, self.weight)


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, self.training)


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        import numpy as np
        self.kernel = kernel_size
        self.stride, self.padding = stride, padding
        lim = 1.0 / np.sqrt(in_channels * kernel_size * kernel_size)
        self.weight = Parameter(np.random.uniform(-lim, lim,
                                                  (out_channels, in_channels, kernel_size, kernel_size)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_channels, dtype=np.float32)) if bias else None

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)


class MaxPool2d(Module):
    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        self.k, self.s = kernel_size, stride

    def forward(self, x):
        return F.max_pool2d(x, self.k, self.s)


class AvgPool2d(Module):
    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        self.k, self.s = kernel_size, stride

    def forward(self, x):
        return F.avg_pool2d(x, self.k, self.s)


class BatchNorm1d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        import numpy as np
        self.weight = Parameter(np.ones(num_features, dtype=np.float32))
        self.bias = Parameter(np.zeros(num_features, dtype=np.float32))
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)
        self.eps, self.momentum = eps, momentum

    def forward(self, x):
        mean = x.mean(axis=0)
        var = ((x - mean) ** 2).mean(axis=0)
        if self.training:
            self.running_mean = self.momentum * mean.data + (1 - self.momentum) * self.running_mean
            self.running_var = self.momentum * var.data + (1 - self.momentum) * self.running_var
        else:
            mean = Tensor(self.running_mean)
            var = Tensor(self.running_var)
        xhat = (x - mean) / ((var + self.eps) ** 0.5)
        return xhat * self.weight + self.bias


class Bilinear(Module):
    def __init__(self, in1, in2, out_features, bias=True):
        super().__init__()
        import numpy as np
        lim = np.sqrt(1.0 / in1)
        self.weight = Parameter(np.random.uniform(-lim, lim, (out_features, in1, in2)).astype(np.float32))
        self.bias = Parameter(np.zeros(out_features, dtype=np.float32)) if bias else None

    def forward(self, x1, x2):
        # (N,in1) x (N,in2) -> (N,out)
        prod = x1.unsqueeze(2) * x2.unsqueeze(1)     # (N,in1,in2)
        out = prod.reshape(prod.shape[0], -1) @ self.weight.reshape(self.weight.shape[0], -1).T
        if self.bias is not None:
            out = out + self.bias
        return out


class MultiheadAttention(Module):
    def __init__(self, embed_dim, num_heads, bias=True):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.d, self.h, self.dh = embed_dim, num_heads, embed_dim // num_heads
        self.qkv = Linear(embed_dim, 3 * embed_dim, bias)
        self.out_proj = Linear(embed_dim, embed_dim, bias)

    def forward(self, x, mask=None):
        d, dh = self.d, self.dh
        qkv = self.qkv(x)
        heads = []
        for k in range(self.h):
            q = slice_last(qkv, k * dh, (k + 1) * dh)
            kk = slice_last(qkv, d + k * dh, d + (k + 1) * dh)
            v = slice_last(qkv, 2 * d + k * dh, 2 * d + (k + 1) * dh)
            sc = (q @ kk.T) * (1.0 / (dh ** 0.5))
            if mask is not None:
                sc = sc + mask
            heads.append(sc.softmax(axis=-1) @ v)
        return self.out_proj(cat(heads, dim=-1))


class TransformerEncoderLayer(Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiheadAttention(d_model, nhead)
        self.drop1 = Dropout(dropout)
        self.ln2 = LayerNorm(d_model)
        self.fc1 = Linear(d_model, dim_feedforward)
        self.fc2 = Linear(dim_feedforward, d_model)
        self.drop2 = Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop1(self.attn(self.ln1(x), mask))
        h = self.fc2(self.drop1(self.fc1(self.ln2(x)).relu()))
        return x + self.drop2(h)


class _Loss(Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def _reduce(self, x):
        if self.reduction == "mean":
            return x.mean()
        if self.reduction == "sum":
            return x.sum()
        return x


class MSELoss(_Loss):
    def forward(self, pred, target):
        if not isinstance(target, Tensor):
            target = Tensor(target)
        return self._reduce((pred - target) ** 2)


class L1Loss(_Loss):
    def forward(self, pred, target):
        if not isinstance(target, Tensor):
            target = Tensor(target)
        return self._reduce((pred - target).abs())


class CrossEntropyLoss(_Loss):
    def __init__(self, weight=None, reduction="mean"):
        super().__init__(reduction)
        self.weight = weight

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, self.reduction)


class NLLLoss(_Loss):
    def forward(self, log_probs, target):
        return F.nll_loss(log_probs, target, self.reduction)


class BCELoss(_Loss):
    def forward(self, pred, target):
        return self._reduce(F.binary_cross_entropy(pred, target))


class BCEWithLogitsLoss(_Loss):
    def forward(self, logits, target):
        return self._reduce(F.binary_cross_entropy(logits.sigmoid(), target))


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = Parameter(np.ones(dim, dtype=np.float32))
        self.bias = Parameter(np.zeros(dim, dtype=np.float32))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        xhat = (x - mean) / ((var + self.eps) ** 0.5)
        return xhat * self.weight + self.bias

class GroupNorm(Module):
    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        import numpy as np
        self.g, self.c, self.eps = num_groups, num_channels, eps
        self.weight = Parameter(np.ones(num_channels, dtype=np.float32))
        self.bias = Parameter(np.zeros(num_channels, dtype=np.float32))

    def forward(self, x):
        # x: (N,C,H,W)
        N, C, H, W = x.shape
        v = x.reshape(N, self.g, C // self.g * H * W)
        mean = v.mean(axis=-1, keepdims=True)
        var = ((v - mean) ** 2).mean(axis=-1, keepdims=True)
        xh = (v - mean) / ((var + self.eps) ** 0.5)
        xh = xh.reshape(N, C, H, W)
        return xh * self.weight.reshape(1, C, 1, 1) + self.bias.reshape(1, C, 1, 1)


class InstanceNorm2d(Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        import numpy as np
        self.c, self.eps = num_channels, eps
        self.weight = Parameter(np.ones(num_channels, dtype=np.float32))
        self.bias = Parameter(np.zeros(num_channels, dtype=np.float32))

    def forward(self, x):
        mean = x.mean(axis=(2, 3), keepdims=True)
        var = ((x - mean) ** 2).mean(axis=(2, 3), keepdims=True)
        xh = (x - mean) / ((var + self.eps) ** 0.5)
        return xh * self.weight.reshape(1, self.c, 1, 1) + self.bias.reshape(1, self.c, 1, 1)


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.softmax(axis=self.dim)


class LogSoftmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.log_softmax(axis=self.dim)


class Identity(Module):
    def forward(self, x):
        return x


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        self.modules = list(modules)

    def __len__(self):
        return len(self.modules)

    def __getitem__(self, i):
        return self.modules[i]

    def append(self, m):
        self.modules.append(m)

    def forward(self, x):
        for m in self.modules:
            x = m(x)
        return x


class KLDivLoss(_Loss):
    def forward(self, log_pred, target):
        return F.kl_div(log_pred, target, self.reduction)


class SmoothL1Loss(_Loss):
    def __init__(self, beta=1.0, reduction="mean"):
        super().__init__(reduction)
        self.beta = beta

    def forward(self, pred, target):
        return F.smooth_l1_loss(pred, target, self.beta, self.reduction)


class HingeLoss(_Loss):
    def __init__(self, margin=1.0, reduction="mean"):
        super().__init__(reduction)
        self.margin = margin

    def forward(self, pred, target):
        return F.hinge_loss(pred, target, self.margin, self.reduction)


class TripletMarginLoss(_Loss):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return F.triplet_margin_loss(anchor, positive, negative, self.margin)


class ELU(Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return F.elu(x, self.alpha)


class SELU(Module):
    def forward(self, x):
        return F.selu(x)


class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.slope = negative_slope

    def forward(self, x):
        return F.leaky_relu(x, self.slope)


class ReLU6(Module):
    def forward(self, x):
        return F.relu6(x)


class Hardtanh(Module):
    def __init__(self, min_val=-1.0, max_val=1.0):
        super().__init__()
        self.lo, self.hi = min_val, max_val

    def forward(self, x):
        return F.hardtanh(x, self.lo, self.hi)


class Hardshrink(Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return F.hardshrink(x, self.lambd)


class Softshrink(Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return F.softshrink(x, self.lambd)


class Softsign(Module):
    def forward(self, x):
        return F.softsign(x)


class Tanhshrink(Module):
    def forward(self, x):
        return F.tanhshrink(x)


class Softplus(Module):
    def __init__(self, beta=1.0, threshold=20.0):
        super().__init__()
        self.beta, self.threshold = beta, threshold

    def forward(self, x):
        return F.softplus(x, self.beta, self.threshold)


class LogSigmoid(Module):
    def forward(self, x):
        return F.logsigmoid(x)


class PReLU(Module):
    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()
        import numpy as np
        self.weight = Parameter(np.full(num_parameters, init, dtype=np.float32))

    def forward(self, x):
        return F.prelu(x, self.weight)


class Threshold(Module):
    def __init__(self, threshold, value=0.0):
        super().__init__()
        self.th, self.val = threshold, value

    def forward(self, x):
        return F.threshold(x, self.th, self.val)


class GLU(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return F.glu(x, self.dim)


class PoissonNLLLoss(_Loss):
    def __init__(self, log_input=True, full=False, eps=1e-8, reduction="mean"):
        super().__init__(reduction)
        self.log_input, self.full, self.eps = log_input, full, eps

    def forward(self, pred, target):
        return F.poisson_nll_loss(pred, target, self.log_input, self.full, self.eps)


class SoftMarginLoss(_Loss):
    def forward(self, pred, target):
        return F.soft_margin_loss(pred, target)


class MultiMarginLoss(_Loss):
    def __init__(self, p=1, margin=1.0):
        super().__init__()
        self.p, self.margin = p, margin

    def forward(self, pred, target):
        return F.multi_margin_loss(pred, target, self.p, self.margin)


class CosineEmbeddingLoss(_Loss):
    def __init__(self, margin=0.0):
        super().__init__()
        self.margin = margin

    def forward(self, x1, x2, target):
        return F.cosine_embedding_loss(x1, x2, target, self.margin)


class MarginRankingLoss(_Loss):
    def __init__(self, margin=0.0):
        super().__init__()
        self.margin = margin

    def forward(self, x1, x2, target):
        return F.margin_ranking_loss(x1, x2, target, self.margin)


class GaussianNLLLoss(_Loss):
    def __init__(self, full=False, eps=1e-6):
        super().__init__()
        self.full, self.eps = full, eps

    def forward(self, pred, target, var):
        return F.gaussian_nll_loss(pred, target, var, self.full, self.eps)


class HuberLoss(_Loss):
    def __init__(self, delta=1.0, reduction="mean"):
        super().__init__(reduction)
        self.delta = delta

    def forward(self, pred, target):
        return F.huber_loss(pred, target, self.delta)


# RNN families (di akhir untuk hindari circular import)
from .rnn import RNN, LSTM, GRU, RNNCell, LSTMCell, GRUCell


# layer tambahan (conv3d, transpose conv, adaptive pool, transformer decoder, dll.)
from .nn_extra import *  # noqa: F401,F403
