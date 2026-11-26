"""Fungsi loss & aktivasi c-torch."""
import numpy as np

from .tensor import Tensor, gather, _data, where, slice_last

relu = lambda x: x.relu()
sigmoid = lambda x: x.sigmoid()
tanh = lambda x: x.tanh()
softmax = lambda x, axis=-1: x.softmax(axis=axis)
log_softmax = lambda x, axis=-1: x.log_softmax(axis=axis)


def cross_entropy(logits, targets, reduction="mean"):
    """targets: list/array int atau Tensor berisi index."""
    if isinstance(targets, Tensor):
        idx = targets.data.astype(np.int64)
    else:
        idx = np.asarray(targets, dtype=np.int64)
    lp = logits.log_softmax(axis=-1)
    nll = -gather(lp, idx)
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    return nll


def mse_loss(pred, target):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    return ((pred - target) ** 2).mean()


def nll_loss(log_probs, targets, reduction="mean"):
    if isinstance(targets, Tensor):
        idx = targets.data.astype(np.int64)
    else:
        idx = np.asarray(targets, dtype=np.int64)
    out = -gather(log_probs, idx)
    return out.mean() if reduction == "mean" else out.sum() if reduction == "sum" else out


def conv2d(x, weight, bias=None, stride=1, padding=0):
    """Conv2D dengan backward manual (im2col-style einsum)."""
    N, C, H, W = x.shape
    O, _, kH, kW = weight.shape
    xp = np.pad(x.data, ((0, 0), (0, 0), (padding, padding), (padding, padding))) if padding else x.data
    Ho = (H + 2 * padding - kH) // stride + 1
    Wo = (W + 2 * padding - kW) // stride + 1
    out = np.zeros((N, O, Ho, Wo), dtype=np.float32)
    patches = []
    for i in range(Ho):
        for j in range(Wo):
            p = xp[:, :, i * stride:i * stride + kH, j * stride:j * stride + kW]
            patches.append(p)
            v = np.einsum("ncij,ocij->no", p, weight.data)
            if bias is not None:
                v = v + bias.data
            out[:, :, i, j] = v
    children = [x, weight] + ([bias] if bias is not None else [])
    outT = Tensor(out, requires_grad=any(t.requires_grad for t in children))
    outT._prev = children
    X, Wt, B = x, weight, bias

    def _backward():
        g = outT.grad
        dxp = np.zeros_like(xp)
        dW = np.zeros_like(Wt.data)
        dB = np.zeros(O, dtype=np.float32) if B is not None else None
        k = 0
        for i in range(Ho):
            for j in range(Wo):
                p = patches[k]
                k += 1
                gi = g[:, :, i, j]
                dW += np.einsum("no,ncij->ocij", gi, p)
                if dB is not None:
                    dB += gi.sum(axis=0)
                dxp[:, :, i * stride:i * stride + kH, j * stride:j * stride + kW] += \
                    np.einsum("no,ocij->ncij", gi, Wt.data)
        if X.requires_grad:
            if padding:
                X.grad += dxp[:, :, padding:padding + H, padding:padding + W]
            else:
                X.grad += dxp
        if Wt.requires_grad:
            Wt.grad += dW
        if B is not None and B.requires_grad:
            B.grad += dB
    outT._backward = _backward
    return outT


def max_pool2d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, H, W = x.shape
    Ho, Wo = (H - kernel_size) // stride + 1, (W - kernel_size) // stride + 1
    out = np.zeros((N, C, Ho, Wo), dtype=np.float32)
    idx = np.zeros((N, C, Ho, Wo, 2), dtype=np.int64)
    for i in range(Ho):
        for j in range(Wo):
            win = x.data[:, :, i * stride:i * stride + kernel_size,
                         j * stride:j * stride + kernel_size]
            flat = win.reshape(N, C, -1)
            am = flat.argmax(axis=2)
            out[:, :, i, j] = np.take_along_axis(flat, am[:, :, None], axis=2)[:, :, 0]
            idx[:, :, i, j, 0] = i * stride + am // kernel_size
            idx[:, :, i, j, 1] = j * stride + am % kernel_size
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            for i in range(Ho):
                for j in range(Wo):
                    a = idx[:, :, i, j, 0]
                    b = idx[:, :, i, j, 1]
                    np.add.at(g, (np.arange(N)[:, None], np.arange(C)[None, :], a, b),
                              outT.grad[:, :, i, j])
            X.grad += g
    outT._backward = _backward
    return outT


def avg_pool2d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, H, W = x.shape
    Ho, Wo = (H - kernel_size) // stride + 1, (W - kernel_size) // stride + 1
    out = np.zeros((N, C, Ho, Wo), dtype=np.float32)
    for i in range(Ho):
        for j in range(Wo):
            out[:, :, i, j] = x.data[:, :, i * stride:i * stride + kernel_size,
                                     j * stride:j * stride + kernel_size].mean(axis=(2, 3))
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            k = 1.0 / (kernel_size * kernel_size)
            for i in range(Ho):
                for j in range(Wo):
                    g[:, :, i * stride:i * stride + kernel_size,
                      j * stride:j * stride + kernel_size] += outT.grad[:, :, i:i + 1, j:j + 1] * k
            X.grad += g
    outT._backward = _backward
    return outT


def dropout(x, p=0.5, training=True):
    if not training or p == 0:
        return x
    mask = (np.random.rand(*x.shape) >= p).astype(np.float32)
    out = Tensor._make(x.data * mask / (1 - p), [x], x.requires_grad)
    X = x

    def _backward():
        if X.requires_grad:
            X.grad += out.grad * mask / (1 - p)
    out._backward = _backward
    return out


def silu(x):
    return x * x.sigmoid()


def gelu(x, approximate="tanh"):
    if approximate == "tanh":
        c = Tensor(0.7978845608)
        d = Tensor(0.044715)
        return 0.5 * x * (1 + (c * (x + d * x ** 3)).tanh())
    # exact erf via numpy (non-differentiable fallback)
    import math
    erf = np.vectorize(math.erf)
    return Tensor((0.5 * x.data * (1 + erf(x.data / np.sqrt(2)))).astype(np.float32))


def elu(x, alpha=1.0):
    return where(x > 0, x, Tensor(alpha) * ((x.exp() - 1)))


def selu(x):
    return Tensor(1.050700987) * where(x > 0, x, Tensor(1.673263242) * (x.exp() - 1))


def leaky_relu(x, negative_slope=0.01):
    return where(x > 0, x, Tensor(negative_slope) * x)


def relu6(x):
    return x.clamp(0.0, 6.0)


def hardtanh(x, min_val=-1.0, max_val=1.0):
    return x.clamp(min_val, max_val)


def hardshrink(x, lambd=0.5):
    return where(x.abs() > lambd, x, Tensor(0.0))


def softshrink(x, lambd=0.5):
    return where(x > lambd, x - lambd, where(x < -lambd, x + lambd, Tensor(0.0)))


def softsign(x):
    return x / (1 + x.abs())


def tanhshrink(x):
    return x - x.tanh()


def softplus(x, beta=1.0, threshold=20.0):
    return (x * beta).exp().log() / beta


def logsigmoid(x):
    return -softplus(-x)


def prelu(x, weight):
    w = weight if isinstance(weight, Tensor) else Tensor(weight)
    return where(x > 0, x, w * x)


def threshold(x, threshold_value, value=0.0):
    return where(x > threshold_value, x, Tensor(value))


def glu(x, dim=-1):
    cut = x.shape[dim] // 2
    if dim == -1 or dim == x.ndim - 1:
        a, b = slice_last(x, 0, cut), slice_last(x, cut, x.shape[-1])
    else:
        from .tensor import _slice_dim
        a = _slice_dim(x, dim, 0, cut)
        b = _slice_dim(x, dim, cut, x.shape[dim])
    return a * b.sigmoid()


def poisson_nll_loss(log_pred, target, log_input=True, full=False, eps=1e-8):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    pred = log_pred if log_input else log_pred.log()
    loss = pred.exp() - target * log_pred if log_input else log_pred - target * pred.log()
    if full:
        t = target.data
        loss = loss + Tensor((t * np.log(np.maximum(t, 1)) - t).astype(np.float32))
    return loss.mean()


def soft_margin_loss(pred, target):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    return (1 + (-pred * target).exp()).log().mean()


def multi_margin_loss(pred, target, p=1, margin=1.0):
    idx = target.data.astype(np.int64) if isinstance(target, Tensor) else np.asarray(target, dtype=np.int64)
    n, c = pred.shape
    correct = gather(pred, idx).reshape(-1, 1)
    allv = pred.data.copy()
    allv[np.arange(n), idx] = -1e9
    maxother = Tensor(np.max(allv, axis=1).astype(np.float32))
    return (Tensor(margin) - correct + maxother).clamp(0.0).mean()


def cosine_embedding_loss(x1, x2, target, margin=0.0):
    cos = cosine_similarity(x1, x2).reshape(-1)
    t = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=np.float32)
    loss = where(Tensor(t) == 1, 1 - cos,
                 where(Tensor(t) == -1, (cos - margin).clamp(0.0), Tensor(0.0)))
    return loss.mean()


def margin_ranking_loss(x1, x2, target, margin=0.0):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    return (Tensor(-1.0) * target * (x1 - x2) + margin).clamp(0.0).mean()


def gaussian_nll_loss(pred, target, var, full=False, eps=1e-6):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    loss = 0.5 * ((pred - target) ** 2 / (var + eps)).mean() + 0.5 * var.log().mean()
    if full:
        loss = loss + Tensor(np.float32(np.log(2 * np.pi)) / 2)
    return loss


def huber_loss(pred, target, delta=1.0):
    return smooth_l1_loss(pred, target, delta)


def one_hot(labels, num_classes):
    idx = np.asarray(labels.data if isinstance(labels, Tensor) else labels, dtype=np.int64)
    out = np.zeros((len(idx), num_classes), dtype=np.float32)
    out[np.arange(len(idx)), idx] = 1.0
    return Tensor(out)


def pad(x, pads, value=0.0):
    """pads: (left, right, top, bottom) untuk tensor 4D."""
    l, r, t, b = pads
    out = Tensor._make(np.pad(x.data, ((0, 0), (0, 0), (t, b), (l, r)),
                              constant_values=value), [x], x.requires_grad)
    A = x

    def _backward():
        if A.requires_grad:
            A.grad += out.grad[:, :, t:t + A.shape[2], l:l + A.shape[3]]
    out._backward = _backward
    return out


def normalize(x, p=2, dim=1, eps=1e-12):
    norm = (x.abs() ** p).sum(axis=dim, keepdims=True) ** (1.0 / p)
    return x / norm.clamp(eps)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    return (normalize(x1, 2, dim, eps) * normalize(x2, 2, dim, eps)).sum(axis=dim)


def pairwise_distance(x1, x2, p=2, eps=1e-6):
    return ((x1 - x2).abs() ** p).sum(axis=-1) ** (1.0 / p)


def interpolate(x, size=None, scale_factor=None, mode="nearest"):
    """Upsample/adaptive pool 4D (N,C,H,W). mode: nearest|avg|max."""
    if size is None:
        size = (int(x.shape[2] * scale_factor), int(x.shape[3] * scale_factor))
    Ho, Wo = size
    H, W = x.shape[2], x.shape[3]
    if mode == "nearest":
        yi = (np.arange(Ho) * H / Ho).astype(np.int64)
        xi = (np.arange(Wo) * W / Wo).astype(np.int64)
        out = Tensor._make(x.data[:, :, yi[:, None], xi[None, :]], [x], x.requires_grad)
        A = x

        def _backward():
            if A.requires_grad:
                g = np.zeros_like(A.data)
                np.add.at(g, (np.arange(A.shape[0])[:, None, None, None],
                              np.arange(A.shape[1])[None, :, None, None],
                              yi[:, None], xi[None, :]), out.grad)
                A.grad += g
        out._backward = _backward
        return out

    ys = (np.arange(Ho + 1) * H / Ho).astype(np.int64)
    xs = (np.arange(Wo + 1) * W / Wo).astype(np.int64)
    out = np.zeros((x.shape[0], x.shape[1], Ho, Wo), dtype=np.float32)
    argy = np.zeros((Ho, W), dtype=np.int64)
    argx = np.zeros((H, Wo), dtype=np.int64)
    for i in range(Ho):
        for j in range(Wo):
            win = x.data[:, :, ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)]
            if mode == "avg":
                out[:, :, i, j] = win.mean(axis=(2, 3))
            else:
                flat = win.reshape(x.shape[0], x.shape[1], -1)
                am = flat.argmax(axis=2)
                out[:, :, i, j] = np.take_along_axis(flat, am[:, :, None], axis=2)[:, :, 0]
                argy[i, :] = ys[i] + am // win.shape[3]
                argx[:, j] = xs[j] + am % win.shape[3]
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if not X.requires_grad:
            return
        g = np.zeros_like(X.data)
        if mode == "avg":
            for i in range(Ho):
                for j in range(Wo):
                    ya, yb = ys[i], max(ys[i + 1], ys[i] + 1)
                    xa, xb = xs[j], max(xs[j + 1], xs[j] + 1)
                    cnt = max((yb - ya) * (xb - xa), 1)
                    g[:, :, ya:yb, xa:xb] += outT.grad[:, :, i:i + 1, j:j + 1] / cnt
        else:
            for i in range(Ho):
                for j in range(Wo):
                    yy = argy[i]
                    xx = argx[:, j]
                    np.add.at(g, (np.arange(X.shape[0])[:, None], np.arange(X.shape[1])[None, :],
                                  yy, xx), outT.grad[:, :, i, j])
        X.grad += g
    outT._backward = _backward
    return outT


def kl_div(log_pred, target, reduction="mean"):
    t = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=np.float32)
    loss = (t * (np.log(np.maximum(t, 1e-12)) - log_pred.data)).sum(axis=-1)
    out = Tensor(loss, requires_grad=False)
    # backward turunan: dL/dlog_pred = -t
    out = Tensor(loss, requires_grad=log_pred.requires_grad)
    out._prev = [log_pred]
    LP = log_pred

    def _backward():
        if LP.requires_grad:
            g = -t
            if reduction == "mean":
                g = g / max(loss.size, 1)
            LP.grad += np.broadcast_to(g, LP.shape) if g.shape != LP.shape else g
    out._backward = _backward
    return out.mean() if reduction == "mean" else out.sum() if reduction == "sum" else out


def smooth_l1_loss(pred, target, beta=1.0, reduction="mean"):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    d = (pred - target).abs()
    loss = Tensor(np.where(d.data < beta, 0.5 * d.data ** 2 / beta,
                           d.data - 0.5 * beta), requires_grad=pred.requires_grad or target.requires_grad)
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


def hinge_loss(pred, target, margin=1.0, reduction="mean"):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    loss = (Tensor(margin) - pred * target).clamp(0.0)
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


def triplet_margin_loss(anchor, positive, negative, margin=1.0):
    dp = pairwise_distance(anchor, positive)
    dn = pairwise_distance(anchor, negative)
    return (dp - dn + margin).clamp(0).mean()


def binary_cross_entropy(pred, target, eps=1e-8):
    if not isinstance(target, Tensor):
        target = Tensor(target)
    return -(target * pred.log() + (1 - target) * (1 - pred).log()).mean()

# fungsi tambahan (conv3d, transpose conv, pooling varian, unfold/fold, dll.)
from .functional_extra import *  # noqa: F401,F403
