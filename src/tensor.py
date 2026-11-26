"""c-torch Tensor: autograd dengan compute graph + backward manual.

Backend NumPy float32, API menyerupai PyTorch.
"""
import numpy as np

_counter = 0
_NO_GRAD = False


class no_grad:
    def __enter__(self):
        global _NO_GRAD
        self.prev = _NO_GRAD
        _NO_GRAD = True
        return self

    def __exit__(self, *args):
        global _NO_GRAD
        _NO_GRAD = self.prev


def _unbroadcast(g, shape):
    """Kembalikan gradien ke shape asal setelah broadcast."""
    g = np.asarray(g)
    while len(g.shape) > len(shape):
        g = g.sum(axis=0)
    for i in range(len(shape)):
        if shape[i] == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def _data(x):
    if isinstance(x, Tensor):
        return x.data
    return np.asarray(x, dtype=np.float32)


def _is_tensor(x):
    return isinstance(x, Tensor)


class Tensor:
    def __init__(self, data, requires_grad=False, dtype=np.float32):
        global _counter
        self.data = np.asarray(data, dtype=dtype)
        self.shape = tuple(self.data.shape)
        self.requires_grad = bool(requires_grad) and not _NO_GRAD
        self.grad = np.zeros(self.shape, dtype=np.float32) if self.requires_grad else None
        self._prev = []
        self._backward = lambda: None
        self._id = _counter
        _counter += 1

    # ------------------------------------------------------------ util
    def item(self):
        return float(self.data.reshape(-1)[0])

    def tolist(self):
        return self.data.tolist()

    def numpy(self):
        return self.data

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def __repr__(self):
        return f"c_torch.Tensor({self.data.tolist()}{', requires_grad=True' if self.requires_grad else ''})"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = _data(value)

    # ------------------------------------------------------------ backward
    def backward(self, gradient=None):
        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError("backward butuh gradient untuk tensor bukan skalar")
            gradient = np.ones_like(self.data)
        topo, seen = [], set()

        def visit(t):
            if t._id in seen:
                return
            seen.add(t._id)
            for c in t._prev:
                visit(c)
            topo.append(t)

        visit(self)
        if self.grad is None:
            self.grad = np.zeros(self.shape, dtype=np.float32)
        self.grad += np.asarray(gradient, dtype=np.float32)
        for t in reversed(topo):
            t._backward()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _make(data, children, req):
        o = Tensor(data, requires_grad=req)
        o._prev = list(children)
        return o

    # ------------------------------------------------------------ ops
    def __add__(self, other):
        other = other if _is_tensor(other) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor._make(self.data + other.data, [self, other], req)
        a, b = self, other

        def _backward():
            if a.requires_grad:
                a.grad += _unbroadcast(out.grad, a.shape)
            if b.requires_grad:
                b.grad += _unbroadcast(out.grad, b.shape)
        out._backward = _backward
        return out

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __neg__(self):
        req = self.requires_grad
        out = Tensor._make(-self.data, [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad -= out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if _is_tensor(other) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor._make(self.data * other.data, [self, other], req)
        a, b = self, other

        def _backward():
            if a.requires_grad:
                a.grad += _unbroadcast(out.grad * b.data, a.shape)
            if b.requires_grad:
                b.grad += _unbroadcast(out.grad * a.data, b.shape)
        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = other if _is_tensor(other) else Tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return (Tensor(other)) / self

    def __pow__(self, k):
        req = self.requires_grad
        out = Tensor._make(self.data ** k, [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * k * (a.data ** (k - 1))
        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = other if _is_tensor(other) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor._make(self.data @ other.data, [self, other], req)
        a, b = self, other

        def _backward():
            if a.requires_grad:
                a.grad += out.grad @ b.data.T
            if b.requires_grad:
                b.grad += a.data.T @ out.grad
        out._backward = _backward
        return out

    # ------------------------------------------------------------ shape ops
    @property
    def T(self):
        req = self.requires_grad
        out = Tensor._make(self.data.T, [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad.T
        out._backward = _backward
        return out

    def transpose(self, *axes):
        axes = axes or (1, 0)
        req = self.requires_grad
        out = Tensor._make(np.transpose(self.data, axes), [self], req)
        a = self

        def _backward():
            inv = np.argsort(axes)
            if a.requires_grad:
                a.grad += np.transpose(out.grad, inv)
        out._backward = _backward
        return out

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        req = self.requires_grad
        out = Tensor._make(self.data.reshape(shape), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad.reshape(a.shape)
        out._backward = _backward
        return out

    def view(self, *shape):
        return self.reshape(*shape)

    def flatten(self, start=0):
        return self.reshape(self.shape[:start] + (-1,))

    # ------------------------------------------------------------ reductions
    def sum(self, axis=None, keepdims=False):
        req = self.requires_grad
        out = Tensor._make(self.data.sum(axis=axis, keepdims=keepdims), [self], req)
        a = self
        axes = (axis,) if isinstance(axis, int) else axis

        def _backward():
            if a.requires_grad:
                g = out.grad
                if axes is not None and not keepdims:
                    for ax in sorted(axes):
                        g = np.expand_dims(g, axis=ax)
                a.grad += np.broadcast_to(g, a.shape)
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        elif isinstance(axis, tuple):
            n = 1
            for ax in axis:
                n *= self.data.shape[ax]
        else:
            n = self.data.shape[axis]
        req = self.requires_grad
        out = Tensor._make(self.data.mean(axis=axis, keepdims=keepdims), [self], req)
        a = self
        axes = (axis,) if isinstance(axis, int) else axis

        def _backward():
            if a.requires_grad:
                g = out.grad / n
                if axes is not None and not keepdims:
                    for ax in sorted(axes):
                        g = np.expand_dims(g, axis=ax)
                a.grad += np.broadcast_to(g, a.shape)
        out._backward = _backward
        return out

    def max(self, axis=None, keepdims=False):
        req = self.requires_grad
        idx = None if axis is None else np.argmax(self.data, axis=axis)
        out = Tensor._make(self.data.max(axis=axis, keepdims=keepdims), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                if axis is None:
                    g = np.zeros_like(a.data)
                    g[np.unravel_index(np.argmax(a.data), a.shape)] = out.grad
                else:
                    g = np.zeros_like(a.data)
                    np.put_along_axis(g, np.expand_dims(idx, axis), out.grad, axis=axis)
                a.grad += g
        out._backward = _backward
        return out

    # ------------------------------------------------------------ activations
    def relu(self):
        req = self.requires_grad
        out = Tensor._make(np.maximum(0.0, self.data), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * (a.data > 0)
        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor._make(s, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * s * (1.0 - s)
        out._backward = _backward
        return out

    def tanh(self):
        v = np.tanh(self.data)
        out = Tensor._make(v, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * (1.0 - v ** 2)
        out._backward = _backward
        return out

    def exp(self):
        v = np.exp(self.data)
        out = Tensor._make(v, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * v
        out._backward = _backward
        return out

    def log(self):
        out = Tensor._make(np.log(np.maximum(self.data, 1e-12)), [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad / np.maximum(a.data, 1e-12)
        out._backward = _backward
        return out

    def softmax(self, axis=-1):
        e = np.exp(self.data - self.data.max(axis=axis, keepdims=True))
        p = e / e.sum(axis=axis, keepdims=True)
        out = Tensor._make(p, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                g = out.grad
                a.grad += p * (g - (g * p).sum(axis=axis, keepdims=True))
        out._backward = _backward
        return out

    def log_softmax(self, axis=-1):
        m = self.data.max(axis=axis, keepdims=True)
        z = self.data - m
        lp = z - np.log(np.exp(z).sum(axis=axis, keepdims=True))
        out = Tensor._make(lp, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                p = np.exp(lp)
                a.grad += out.grad - p * out.grad.sum(axis=axis, keepdims=True)
        out._backward = _backward
        return out


    # ------------------------------------------------------------ more ops
    def abs(self):
        out = Tensor._make(np.abs(self.data), [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * np.sign(a.data)
        out._backward = _backward
        return out

    def sqrt(self):
        v = np.sqrt(np.maximum(self.data, 0.0))
        out = Tensor._make(v, [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad / (2.0 * np.maximum(v, 1e-12))
        out._backward = _backward
        return out

    def sign(self):
        return Tensor(np.sign(self.data), False)

    def clamp(self, lo=None, hi=None):
        out = Tensor._make(np.clip(self.data, lo, hi), [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                mask = np.ones(a.shape, dtype=bool)
                if lo is not None:
                    mask &= a.data >= lo
                if hi is not None:
                    mask &= a.data <= hi
                a.grad += out.grad * mask
        out._backward = _backward
        return out

    def round(self):
        return Tensor(np.round(self.data), False)

    def floor(self):
        return Tensor(np.floor(self.data), False)

    def ceil(self):
        return Tensor(np.ceil(self.data), False)

    def var(self, axis=None, keepdims=False, correction=0):
        mean = self.mean(axis=axis, keepdims=True)
        sq = ((self - mean) ** 2).sum(axis=axis, keepdims=keepdims)
        n = self.data.size if axis is None else self.data.shape[axis]
        return sq / max(n - correction, 1)

    def std(self, axis=None, keepdims=False, correction=0):
        return self.var(axis=axis, keepdims=keepdims, correction=correction).sqrt()

    def prod(self, axis=None, keepdims=False):
        req = self.requires_grad
        out = Tensor._make(self.data.prod(axis=axis, keepdims=keepdims), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                p = out.grad * out.data
                if axis is not None and not keepdims:
                    p = np.expand_dims(p, axis=axis)
                a.grad += np.broadcast_to(p, a.shape) / np.maximum(a.data, 1e-12)
        out._backward = _backward
        return out

    def cumsum(self, axis=0):
        req = self.requires_grad
        out = Tensor._make(np.cumsum(self.data, axis=axis), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += np.cumsum(out.grad[::-1], axis=axis)[::-1]
        out._backward = _backward
        return out

    def chunk(self, chunks, dim=0):
        size = (self.shape[dim] + chunks - 1) // chunks
        return self.split(size, dim=dim)

    def split(self, split_size, dim=0):
        out = []
        start = 0
        while start < self.shape[dim]:
            end = min(start + split_size, self.shape[dim])
            sl = [slice(None)] * self.ndim
            sl[dim] = slice(start, end)
            out.append(slice_last(self, start, end) if dim == self.ndim - 1
                       else _slice_dim(self, dim, start, end))
            start = end
        return out

    def topk(self, k, dim=-1, largest=True):
        if dim < 0:
            dim += self.ndim
        order = np.argsort(-self.data if largest else self.data, axis=dim)
        idx = np.take(order, np.arange(min(k, self.shape[dim])), axis=dim)
        vals = np.take_along_axis(self.data, idx, axis=dim)
        return Tensor(vals, False), Tensor(idx.astype(np.float32), False)

    def sort(self, dim=-1, descending=False):
        if dim < 0:
            dim += self.ndim
        idx = np.argsort(-self.data if descending else self.data, axis=dim)
        return Tensor(np.take_along_axis(self.data, idx, axis=dim), False), \
            Tensor(idx.astype(np.float32), False)

    def maximum(self, other):
        o = _data(other)
        return Tensor(np.maximum(self.data, o), False)

    def minimum(self, other):
        o = _data(other)
        return Tensor(np.minimum(self.data, o), False)

    def argmax(self, axis=None):
        return Tensor(np.argmax(self.data, axis=axis).astype(np.float32), False)

    def argmin(self, axis=None):
        return Tensor(np.argmin(self.data, axis=axis).astype(np.float32), False)

    def min(self, axis=None, keepdims=False):
        req = self.requires_grad
        out = Tensor._make(self.data.min(axis=axis, keepdims=keepdims), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                g = np.zeros_like(a.data)
                if axis is None:
                    g[np.unravel_index(np.argmin(a.data), a.shape)] = out.grad
                else:
                    idx = np.argmin(a.data, axis=axis)
                    np.put_along_axis(g, np.expand_dims(idx, axis), out.grad, axis=axis)
                a.grad += g
        out._backward = _backward
        return out

    def unsqueeze(self, dim):
        dim = dim % (self.ndim + 1)
        return self.reshape(*np.insert(self.shape, dim, 1).tolist())

    def squeeze(self, dim=None):
        if dim is None:
            shape = tuple(s for s in self.shape if s != 1)
        else:
            dim = dim % self.ndim
            shape = tuple(self.shape[i] for i in range(self.ndim) if i != dim)
        return self.reshape(*shape)

    def permute(self, *dims):
        return self.transpose(*dims)

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        req = self.requires_grad
        out = Tensor._make(np.broadcast_to(self.data, shape).copy(), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += _unbroadcast(out.grad, a.shape)
        out._backward = _backward
        return out

    def repeat(self, *sizes):
        req = self.requires_grad
        out = Tensor._make(np.tile(self.data, sizes), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += _unbroadcast(out.grad, a.shape)
        out._backward = _backward
        return out

    def index_select(self, dim, index):
        idx = np.asarray(index.data if isinstance(index, Tensor) else index, dtype=np.int64)
        req = self.requires_grad
        out = Tensor._make(np.take(self.data, idx, axis=dim), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                g = np.zeros_like(a.data)
                np.put_along_axis(g, np.expand_dims(idx, axis=dim), out.grad, axis=dim)
                a.grad += g
        out._backward = _backward
        return out

    def masked_fill(self, mask, value):
        m = np.asarray(mask.data if isinstance(mask, Tensor) else mask, dtype=bool)
        req = self.requires_grad
        out = Tensor._make(np.where(m, value, self.data), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad * (~m)
        out._backward = _backward
        return out

    def detach(self):
        return Tensor(self.data.copy(), False)

    def clone(self):
        out = Tensor._make(self.data.copy(), [self], self.requires_grad)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad
        out._backward = _backward
        return out

    def copy_(self, other):
        self.data = _data(other).copy()
        return self

    def requires_grad_(self, mode=True):
        self.requires_grad = bool(mode) and not _NO_GRAD
        if self.requires_grad and self.grad is None:
            self.grad = np.zeros(self.shape, dtype=np.float32)
        return self

    def __lt__(self, other):
        return Tensor(self.data < _data(other), False)

    def __gt__(self, other):
        return Tensor(self.data > _data(other), False)

    def __le__(self, other):
        return Tensor(self.data <= _data(other), False)

    def __ge__(self, other):
        return Tensor(self.data >= _data(other), False)

    def __eq__(self, other):
        return Tensor(self.data == _data(other), False)

    def __hash__(self):
        return self._id

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_backward"] = None
        d["_prev"] = []
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._backward = lambda: None


    # ------------------------------------------------------------ batch ops lanjutan
    def clamp_min(self, v):
        return self.clamp(lo=v)

    def clamp_max(self, v):
        return self.clamp(hi=v)

    def fmod(self, other):
        o = _data(other)
        req = self.requires_grad
        out = Tensor._make(np.fmod(self.data, o), [self], req)
        a = self

        def _backward():
            if a.requires_grad:
                a.grad += out.grad
        out._backward = _backward
        return out

    def __mod__(self, other):
        return self.fmod(other)

    def frac(self):
        return self - Tensor(np.floor(self.data))

    def deg2rad(self):
        return self * (np.pi / 180.0)

    def rad2deg(self):
        return self * (180.0 / np.pi)

    def lerp(self, end, weight):
        e = end if _is_tensor(end) else Tensor(end)
        w = weight if _is_tensor(weight) else Tensor(weight)
        return self + (e - self) * w

    def cross(self, other, dim=-1):
        o = other if _is_tensor(other) else Tensor(other)
        req = self.requires_grad or o.requires_grad
        out = Tensor._make(np.cross(self.data, o.data, axis=dim), [self, o], req)
        A, B = self, o

        def _backward():
            g = out.grad
            if A.requires_grad:
                A.grad += np.cross(o.data, g, axis=dim)
            if B.requires_grad:
                B.grad += np.cross(g, A.data, axis=dim)
        out._backward = _backward
        return out

    def dot(self, other):
        o = other if _is_tensor(other) else Tensor(other)
        return (self.reshape(-1) * o.reshape(-1)).sum()

    def trace(self):
        return self.diagonal().sum()

    def diagonal(self, offset=0, axis1=0, axis2=1):
        req = self.requires_grad
        out = Tensor._make(np.diagonal(self.data, offset=offset, axis1=axis1, axis2=axis2),
                           [self], req)
        A = self

        def _backward():
            if A.requires_grad:
                g = np.zeros_like(A.data)
                idx = np.arange(out.shape[0])
                if A.ndim == 2:
                    r = idx
                    c = idx + offset
                    valid = (c >= 0) & (c < A.shape[1])
                    g[r[valid], c[valid]] = out.grad[valid]
                A.grad += g
        out._backward = _backward
        return out

    def flip(self, dims):
        dims = (dims,) if isinstance(dims, int) else tuple(dims)
        ax = tuple(d % self.ndim for d in dims)
        out = Tensor._make(np.flip(self.data, axis=ax), [self], self.requires_grad)
        A = self

        def _backward():
            if A.requires_grad:
                A.grad += np.flip(out.grad, axis=ax)
        out._backward = _backward
        return out

    def roll(self, shifts, dims=None):
        out = Tensor._make(np.roll(self.data, shifts, axis=dims), [self], self.requires_grad)
        A = self

        def _backward():
            if A.requires_grad:
                sh = shifts if isinstance(shifts, (tuple, list)) else (shifts,)
                neg = tuple(-s for s in sh)
                A.grad += np.roll(out.grad, neg, axis=dims)
        out._backward = _backward
        return out

    def repeat_interleave(self, repeats, dim=None):
        req = self.requires_grad
        out = Tensor._make(np.repeat(self.data, repeats, axis=dim), [self], req)
        A = self

        def _backward():
            if not A.requires_grad:
                return
            if dim is None:
                grp = out.grad.reshape(A.shape + (repeats,)).sum(axis=-1)
                A.grad += grp
            else:
                shape = A.shape[:dim] + (A.shape[dim], repeats) + A.shape[dim + 1:]
                A.grad += out.grad.reshape(shape).sum(axis=dim + 1)
        out._backward = _backward
        return out

    def take(self, indices):
        idx = np.asarray(indices.data if isinstance(indices, Tensor) else indices, dtype=np.int64)
        flat = self.reshape(-1)
        out = Tensor._make(np.take(flat.data, idx), [flat], flat.requires_grad)
        F = flat

        def _backward():
            if F.requires_grad:
                g = np.zeros_like(F.data)
                np.put(g, idx, out.grad)
                F.grad += g.reshape(F.grad.shape)
        out._backward = _backward
        return out

    def masked_select(self, mask):
        m = mask.data if isinstance(mask, Tensor) else np.asarray(mask, dtype=bool)
        return Tensor(self.data[m], False)

    def nonzero(self):
        return Tensor(np.array(np.nonzero(self.data)).T.astype(np.float32), False)

    def isnan(self):
        return Tensor(np.isnan(self.data), False)

    def isfinite(self):
        return Tensor(np.isfinite(self.data), False)

    def nan_to_num(self, nan=0.0, posinf=None, neginf=None):
        d = self.data.copy()
        d[np.isnan(d)] = nan
        if posinf is not None:
            d[np.isposinf(d)] = posinf
        if neginf is not None:
            d[np.isneginf(d)] = neginf
        out = Tensor._make(d, [self], self.requires_grad)
        A = self

        def _backward():
            if A.requires_grad:
                A.grad += out.grad * np.isfinite(A.data)
        out._backward = _backward
        return out

    def argsort(self, dim=-1, descending=False):
        idx = np.argsort(-self.data if descending else self.data, axis=dim)
        return Tensor(idx.astype(np.float32), False)

    def kthvalue(self, k, dim=None):
        if dim is None:
            v = np.sort(self.data.reshape(-1))[k - 1]
            return Tensor(v, False), Tensor(np.float32(k), False)
        idx = np.argsort(self.data, axis=dim)
        take = np.take(idx, k - 1, axis=dim)
        val = np.take_along_axis(self.data, np.expand_dims(take, dim), axis=dim).squeeze(dim)
        return Tensor(val, False), Tensor(take.astype(np.float32), False)

    def median(self, dim=None, keepdims=False):
        if dim is None:
            return Tensor(np.median(self.data), False)
        v = np.median(self.data, axis=dim, keepdims=keepdims)
        idx = np.argmin(np.abs(self.data - np.expand_dims(v, dim) if not keepdims else v), axis=dim)
        return Tensor(v, False), Tensor(idx.astype(np.float32), False)

    def index_fill(self, dim, idx, value):
        ii = np.asarray(idx.data if isinstance(idx, Tensor) else idx, dtype=np.int64)
        d = self.data.copy()
        sl = [slice(None)] * self.ndim
        sl[dim] = ii
        d[tuple(sl)] = value
        out = Tensor._make(d, [self], self.requires_grad)
        A = self

        def _backward():
            if A.requires_grad:
                g = out.grad.copy()
                g[tuple(sl)] = 0
                A.grad += g
        out._backward = _backward
        return out

    def index_copy(self, dim, idx, source):
        ii = np.asarray(idx.data if isinstance(idx, Tensor) else idx, dtype=np.int64)
        src = _data(source)
        d = self.data.copy()
        sl = [slice(None)] * self.ndim
        sl[dim] = ii
        d[tuple(sl)] = src
        out = Tensor._make(d, [self, source], self.requires_grad or _is_tensor(source) and source.requires_grad)
        A, S = self, source

        def _backward():
            if A.requires_grad:
                g = out.grad.copy()
                g[tuple(sl)] = 0
                A.grad += g
            if _is_tensor(S) and S.requires_grad:
                S.grad += np.take(out.grad, ii, axis=dim)
        out._backward = _backward
        return out


# ---------------------------------------------------------------- constructors lanjutan
def tril(x, diagonal=0):
    t = x if _is_tensor(x) else Tensor(x)
    return Tensor(np.tril(_data(t), k=diagonal), False)


def triu(x, diagonal=0):
    t = x if _is_tensor(x) else Tensor(x)
    return Tensor(np.triu(_data(t), k=diagonal), False)


def diag(v, diagonal=0):
    t = v if _is_tensor(v) else Tensor(v)
    return Tensor(np.diag(_data(t).reshape(-1), k=diagonal), False)


def diagflat(v, diagonal=0):
    return diag(v, diagonal)


def meshgrid(*tensors, indexing="xy"):
    arrays = [_data(t).reshape(-1) for t in tensors]
    return [Tensor(a) for a in np.meshgrid(*arrays, indexing=indexing)]


def hstack(tensors):
    return cat(tensors, dim=1 if any(t.ndim > 1 for t in tensors) else 0)


def vstack(tensors):
    return cat([t.unsqueeze(0) if t.ndim == 1 else t for t in tensors], dim=0)


def dstack(tensors):
    return cat([t.unsqueeze(-1) for t in tensors], dim=-1)


def broadcast_tensors(*tensors):
    shapes = [t.shape for t in tensors]
    out = np.broadcast_shapes(*shapes)
    return [t.expand(out) for t in tensors]


def tril_indices(n, k=0, m=None):
    a, b = np.tril_indices(n, k, m)
    return Tensor(a.astype(np.float32)), Tensor(b.astype(np.float32))


def triu_indices(n, k=0, m=None):
    a, b = np.triu_indices(n, k, m)
    return Tensor(a.astype(np.float32)), Tensor(b.astype(np.float32))


# ---------------------------------------------------------------- constructors
def tensor(data, requires_grad=False, dtype=np.float32):
    if isinstance(data, Tensor):
        return Tensor(data.data.copy(), requires_grad=requires_grad, dtype=dtype)
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def zeros(*shape, requires_grad=False):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.zeros(shape, dtype=np.float32), requires_grad)


def ones(*shape, requires_grad=False):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.ones(shape, dtype=np.float32), requires_grad)


def randn(*shape, requires_grad=False):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.random.randn(*shape).astype(np.float32), requires_grad)


def zeros_like(x):
    return zeros(x.shape)


def ones_like(x):
    return ones(x.shape)


def randn_like(x):
    return randn(*x.shape)


def full(shape, value):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.full(shape, value, dtype=np.float32))


def linspace(start, stop, steps):
    return Tensor(np.linspace(start, stop, steps, dtype=np.float32))


def arange(n):
    return Tensor(np.arange(n, dtype=np.float32))


def eye(n):
    return Tensor(np.eye(n, dtype=np.float32))


def cat(tensors, dim=0):
    tensors = [t if _is_tensor(t) else Tensor(t) for t in tensors]
    req = any(t.requires_grad for t in tensors)
    out = Tensor._make(np.concatenate([t.data for t in tensors], axis=dim), tensors, req)

    def _backward():
        off = 0
        for t in tensors:
            if t.requires_grad:
                n = t.shape[dim]
                sl = [slice(None)] * out.ndim
                sl[dim] = slice(off, off + n)
                t.grad += out.grad[tuple(sl)]
                off += n
    out._backward = _backward
    return out


def _slice_dim(t, dim, start, end):
    sl = [slice(None)] * t.ndim
    sl[dim] = slice(start, end)
    out = Tensor._make(t.data[tuple(sl)], [t], t.requires_grad)
    A = t

    def _backward():
        if A.requires_grad:
            A.grad[tuple(sl)] += out.grad
    out._backward = _backward
    return out


def take_along_axis(x, index, dim=-1):
    idx = np.asarray(index.data if isinstance(index, Tensor) else index, dtype=np.int64)
    out = Tensor._make(np.take_along_axis(x.data, idx, axis=dim), [x], x.requires_grad)
    A = x

    def _backward():
        if A.requires_grad:
            g = np.zeros_like(A.data)
            np.put_along_axis(g, idx, out.grad, axis=dim)
            A.grad += g
    out._backward = _backward
    return out


def slice_last(t, start, end):
    out = Tensor._make(t.data[..., start:end], [t], t.requires_grad)
    A = t

    def _backward():
        if A.requires_grad:
            A.grad[..., start:end] += out.grad
    out._backward = _backward
    return out


def stack(tensors, dim=0):
    tensors = [t if _is_tensor(t) else Tensor(t) for t in tensors]
    req = any(t.requires_grad for t in tensors)
    out = Tensor._make(np.stack([t.data for t in tensors], axis=dim), tensors, req)

    def _backward():
        for i, t in enumerate(tensors):
            if t.requires_grad:
                sl = [slice(None)] * out.ndim
                sl[dim] = i
                t.grad += out.grad[tuple(sl)]
    out._backward = _backward
    return out


def where(cond, x, y):
    c = np.asarray(cond.data if isinstance(cond, Tensor) else cond, dtype=bool)
    x, y = (x if _is_tensor(x) else Tensor(x)), (y if _is_tensor(y) else Tensor(y))
    req = x.requires_grad or y.requires_grad
    out = Tensor._make(np.where(c, x.data, y.data), [x, y], req)

    def _backward():
        if x.requires_grad:
            x.grad += out.grad * c
        if y.requires_grad:
            y.grad += out.grad * (~c)
    out._backward = _backward
    return out


def gather(x, index):
    """x: (N,C), index: array[int] (N,) -> (N,) dengan backward."""
    idx = np.asarray(index, dtype=np.int64)
    n = x.shape[0]
    out = Tensor._make(x.data[np.arange(n), idx], [x], x.requires_grad)
    a = x

    def _backward():
        if a.requires_grad:
            g = np.zeros_like(a.data)
            g[np.arange(n), idx] = out.grad
            a.grad += g
    out._backward = _backward
    return out


def embedding(indices, E):
    idx = np.asarray(indices, dtype=np.int64)
    out = Tensor._make(E.data[idx], [E], E.requires_grad)
    EMB = E

    def _backward():
        if EMB.requires_grad:
            np.add.at(EMB.grad, idx, out.grad)
    out._backward = _backward
    return out


Tensor.ndim = property(lambda self: len(self.shape))
