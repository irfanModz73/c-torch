"""Fungsi PyTorch tambahan — CPU friendly, backward manual."""
import numpy as np

from .tensor import Tensor, _data, _is_tensor, _slice_dim
from .functional import conv2d, max_pool2d, avg_pool2d, interpolate


# ---------------------------------------------------------------- conv variants
def conv1d(x, weight, bias=None, stride=1, padding=0):
    return conv2d(x.unsqueeze(-1), weight.unsqueeze(-1), bias, stride, padding).squeeze(-1)


def conv3d(x, weight, bias=None, stride=1, padding=0):
    """x (N,C,D,H,W), weight (O,C,kD,kH,kW)."""
    N, C, D, H, W = x.shape
    O, _, kD, kH, kW = weight.shape
    xp = np.pad(x.data, ((0, 0), (0, 0), (padding, padding),
                         (padding, padding), (padding, padding))) if padding else x.data
    Do = (D + 2 * padding - kD) // stride + 1
    Ho = (H + 2 * padding - kH) // stride + 1
    Wo = (W + 2 * padding - kW) // stride + 1
    out = np.zeros((N, O, Do, Ho, Wo), dtype=np.float32)
    patches = []
    for di in range(Do):
        for hi in range(Ho):
            for wi in range(Wo):
                p = xp[:, :, di * stride:di * stride + kD,
                       hi * stride:hi * stride + kH, wi * stride:wi * stride + kW]
                patches.append((di, hi, wi, p))
                v = np.einsum("ncijk,ocijk->no", p, weight.data)
                if bias is not None:
                    v = v + bias.data
                out[:, :, di, hi, wi] = v
    children = [x, weight] + ([bias] if bias is not None else [])
    outT = Tensor(out, requires_grad=any(c.requires_grad for c in children))
    outT._prev = children
    X, Wt, B = x, weight, bias

    def _backward():
        g = outT.grad
        dxp = np.zeros_like(xp)
        dW = np.zeros_like(Wt.data)
        dB = np.zeros(O, dtype=np.float32) if B is not None else None
        for di, hi, wi, p in patches:
            gi = g[:, :, di, hi, wi]
            dW += np.einsum("no,ncijk->ocijk", gi, p)
            if dB is not None:
                dB += gi.sum(0)
            dxp[:, :, di * stride:di * stride + kD,
                hi * stride:hi * stride + kH, wi * stride:wi * stride + kW] += \
                np.einsum("no,ocijk->ncijk", gi, Wt.data)
        if X.requires_grad:
            if padding:
                X.grad += dxp[:, :, padding:padding + D, padding:padding + H, padding:padding + W]
            else:
                X.grad += dxp
        if Wt.requires_grad:
            Wt.grad += dW
        if B is not None and B.requires_grad:
            B.grad += dB
    outT._backward = _backward
    return outT


def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0):
    """weight: (C_in, C_out, kH, kW)."""
    N, C, H, W = x.shape
    Cin, Cout, kH, kW = weight.shape
    Ho = (H - 1) * stride - 2 * padding + kH + output_padding
    Wo = (W - 1) * stride - 2 * padding + kW + output_padding
    w = weight.data
    out = np.zeros((N, Cout, Ho, Wo), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for o in range(Cout):
                for a in range(kH):
                    for b in range(kW):
                        ys = a - padding
                        xs = b - padding
                        sl_y = slice(ys, ys + H * stride, stride)
                        sl_x = slice(xs, xs + W * stride, stride)
                        out[n, o, sl_y, sl_x] += x.data[n, c] * w[c, o, a, b]
    if bias is not None:
        out += bias.data.reshape(1, -1, 1, 1)
    children = [x, weight] + ([bias] if bias is not None else [])
    outT = Tensor(out, requires_grad=any(c.requires_grad for c in children))
    outT._prev = children
    X, Wt, B = x, weight, bias

    def _backward():
        g = outT.grad
        dW = np.zeros_like(w)
        dx = np.zeros_like(X.data)
        dB = np.zeros(Cout, dtype=np.float32) if B is not None else None
        for n in range(N):
            for c in range(C):
                for o in range(Cout):
                    for a in range(kH):
                        for b in range(kW):
                            ys, xs = a - padding, b - padding
                            sl_y = slice(ys, ys + H * stride, stride)
                            sl_x = slice(xs, xs + W * stride, stride)
                            gv = g[n, o, sl_y, sl_x]
                            dW[c, o, a, b] += np.sum(gv * X.data[n, c])
                            # scatter properly
                            for i in range(H):
                                for j in range(W):
                                    yy, xx = ys + i * stride, xs + j * stride
                                    if 0 <= yy < Ho and 0 <= xx < Wo:
                                        dx[n, c, i, j] += g[n, o, yy, xx] * w[c, o, a, b]
        if X.requires_grad:
            X.grad += dx
        if Wt.requires_grad:
            Wt.grad += dW
        if B is not None and B.requires_grad:
            B.grad += g.sum(axis=(0, 2, 3))
    outT._backward = _backward
    return outT


# ---------------------------------------------------------------- pooling
def max_pool1d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, L = x.shape
    Lo = (L - kernel_size) // stride + 1
    out = np.zeros((N, C, Lo), dtype=np.float32)
    idx = np.zeros((N, C, Lo), dtype=np.int64)
    for i in range(Lo):
        win = x.data[:, :, i * stride:i * stride + kernel_size]
        am = win.argmax(axis=2)
        out[:, :, i] = np.take_along_axis(win, am[:, :, None], axis=2)[:, :, 0]
        idx[:, :, i] = i * stride + am
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            np.add.at(g, (np.arange(N)[:, None], np.arange(C)[None, :], idx), outT.grad)
            X.grad += g
    outT._backward = _backward
    return outT


def avg_pool1d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, L = x.shape
    Lo = (L - kernel_size) // stride + 1
    out = np.zeros((N, C, Lo), dtype=np.float32)
    for i in range(Lo):
        out[:, :, i] = x.data[:, :, i * stride:i * stride + kernel_size].mean(axis=2)
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            k = 1.0 / kernel_size
            for i in range(Lo):
                g[:, :, i * stride:i * stride + kernel_size] += outT.grad[:, :, i:i + 1] * k
            X.grad += g
    outT._backward = _backward
    return outT


def max_pool3d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, D, H, W = x.shape
    Do, Ho, Wo = (D - kernel_size) // stride + 1, (H - kernel_size) // stride + 1, \
                 (W - kernel_size) // stride + 1
    out = np.zeros((N, C, Do, Ho, Wo), dtype=np.float32)
    idx = np.zeros((N, C, Do, Ho, Wo, 3), dtype=np.int64)
    k = kernel_size
    for di in range(Do):
        for hi in range(Ho):
            for wi in range(Wo):
                win = x.data[:, :, di * stride:di * stride + k,
                             hi * stride:hi * stride + k, wi * stride:wi * stride + k]
                flat = win.reshape(N, C, -1)
                am = flat.argmax(2)
                out[:, :, di, hi, wi] = np.take_along_axis(flat, am[:, :, None], 2)[:, :, 0]
                idx[:, :, di, hi, wi, 0] = di * stride + am // (k * k)
                idx[:, :, di, hi, wi, 1] = hi * stride + (am // k) % k
                idx[:, :, di, hi, wi, 2] = wi * stride + am % k
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            for di in range(Do):
                for hi in range(Ho):
                    for wi in range(Wo):
                        a, b, c = idx[:, :, di, hi, wi, 0], idx[:, :, di, hi, wi, 1], \
                                  idx[:, :, di, hi, wi, 2]
                        np.add.at(g, (np.arange(N)[:, None], np.arange(C)[None, :], a, b, c),
                                  outT.grad[:, :, di, hi, wi])
            X.grad += g
    outT._backward = _backward
    return outT


def avg_pool3d(x, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, D, H, W = x.shape
    Do, Ho, Wo = (D - kernel_size) // stride + 1, (H - kernel_size) // stride + 1, \
                 (W - kernel_size) // stride + 1
    out = np.zeros((N, C, Do, Ho, Wo), dtype=np.float32)
    for di in range(Do):
        for hi in range(Ho):
            for wi in range(Wo):
                out[:, :, di, hi, wi] = x.data[:, :, di * stride:di * stride + kernel_size,
                                               hi * stride:hi * stride + kernel_size,
                                               wi * stride:wi * stride + kernel_size].mean(axis=(2, 3, 4))
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            kk = 1.0 / kernel_size ** 3
            for di in range(Do):
                for hi in range(Ho):
                    for wi in range(Wo):
                        g[:, :, di * stride:di * stride + kernel_size,
                          hi * stride:hi * stride + kernel_size,
                          wi * stride:wi * stride + kernel_size] += \
                            outT.grad[:, :, di:di + 1, hi:hi + 1, wi:wi + 1] * kk
            X.grad += g
    outT._backward = _backward
    return outT


def adaptive_avg_pool2d(x, output_size):
    return interpolate(x, size=output_size, mode="avg")


def adaptive_max_pool2d(x, output_size):
    return interpolate(x, size=output_size, mode="max")


def lp_pool2d(x, norm_type=2.0, kernel_size=2, stride=None):
    stride = stride or kernel_size
    N, C, H, W = x.shape
    Ho, Wo = (H - kernel_size) // stride + 1, (W - kernel_size) // stride + 1
    out = np.zeros((N, C, Ho, Wo), dtype=np.float32)
    wins = []
    for i in range(Ho):
        for j in range(Wo):
            p = x.data[:, :, i * stride:i * stride + kernel_size, j * stride:j * stride + kernel_size]
            wins.append(p)
            out[:, :, i, j] = (np.abs(p) ** norm_type).mean(axis=(2, 3)) ** (1 / norm_type)
    outT = Tensor(out, requires_grad=x.requires_grad)
    outT._prev = [x]
    X = x

    def _backward():
        if X.requires_grad:
            g = np.zeros_like(X.data)
            k = 0
            for i in range(Ho):
                for j in range(Wo):
                    p = wins[k]; k += 1
                    v = outT.grad[:, :, i:i + 1, j:j + 1]
                    sign = np.sign(p) * (np.abs(p) / np.maximum(np.abs(p), 1e-12)) ** (norm_type - 1)
                    g[:, :, i * stride:i * stride + kernel_size,
                      j * stride:j * stride + kernel_size] += v * sign / (kernel_size ** 2)
            X.grad += g
    outT._backward = _backward
    return outT


# ---------------------------------------------------------------- reshape ops
def unfold(x, kernel_size, stride=1, padding=0, dilation=1):
    """Sliding windows -> (N, C*k*k, L)."""
    N, C, H, W = x.shape
    k = kernel_size
    xp = np.pad(x.data, ((0, 0), (0, 0), (padding, padding), (padding, padding))) if padding else x.data
    cols = []
    for i in range(0, H + 2 * padding - k + 1, stride):
        for j in range(0, W + 2 * padding - k + 1, stride):
            cols.append(xp[:, :, i:i + k, j:j + k].reshape(N, -1))
    return Tensor(np.stack(cols, axis=-1).astype(np.float32), False)


def fold(cols, output_size, kernel_size, stride=1, padding=0):
    N, _, L = cols.shape
    H, W = output_size
    k = kernel_size
    out = np.zeros((N, k * k, H, W), dtype=np.float32)
    idx = 0
    for i in range(0, H - k + 1, stride):
        for j in range(0, W - k + 1, stride):
            out[:, :, i:i + k, j:j + k] += cols[:, :, idx].reshape(N, k * k, 1, 1)
            idx += 1
    return Tensor(out, False)


def pixel_shuffle(x, upscale_factor):
    N, C, H, W = x.shape
    r = upscale_factor
    v = x.reshape(N, r, r, C // (r * r), H, W).permute(0, 3, 4, 1, 5, 2).reshape(N, C // (r * r), H * r, W * r)
    return v


def pixel_unshuffle(x, downscale_factor):
    N, C, H, W = x.shape
    r = downscale_factor
    v = x.reshape(N, C, H // r, r, W // r, r).permute(0, 1, 3, 5, 2, 4).reshape(N, C * r * r, H // r, W // r)
    return v


# ---------------------------------------------------------------- norm
def batch_norm(x, running_mean, running_var, weight=None, bias=None,
               training=True, momentum=0.1, eps=1e-5):
    if training:
        mean = x.mean(axis=0)
        var = ((x - mean) ** 2).mean(axis=0)
        running_mean[:] = momentum * mean.data + (1 - momentum) * running_mean
        running_var[:] = momentum * var.data + (1 - momentum) * running_var
    else:
        mean, var = Tensor(running_mean.copy()), Tensor(running_var.copy())
    xh = (x - mean) / ((var + eps) ** 0.5)
    if weight is not None:
        xh = xh * weight
    if bias is not None:
        xh = xh + bias
    return xh


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    axis = tuple(range(x.ndim - len(normalized_shape), x.ndim))
    mean = x.mean(axis=axis, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=axis, keepdims=True)
    xh = (x - mean) / ((var + eps) ** 0.5)
    if weight is not None:
        xh = xh * weight
    if bias is not None:
        xh = xh + bias
    return xh


def local_response_norm(x, size=3, alpha=1e-4, beta=0.75, k=1.0):
    sq = x ** 2
    pad = size // 2
    p = np.pad(sq.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge")
    out = np.zeros_like(x.data)
    H, W = x.shape[2], x.shape[3]
    for y in range(H):
        for z in range(W):
            win = p[:, :, y:y + size, z:z + size]
            s = win.sum(axis=(2, 3)) / (size * size)
            out[:, :, y, z] = x.data[:, :, y, z] / (k + alpha * s) ** beta
    return Tensor(out, False)
