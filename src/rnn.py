"""RNN / LSTM / GRU — murni c-torch Tensor (backward otomatis lewat graph)."""
import numpy as np

from .tensor import Tensor, zeros, slice_last, _slice_dim, stack
from .nn import Module, Parameter


class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity="tanh"):
        super().__init__()
        self.i, self.h, self.bias = input_size, hidden_size, bias
        self.nonlinearity = nonlinearity
        lim = 1.0 / np.sqrt(hidden_size)
        self.weight_ih = Parameter(np.random.uniform(-lim, lim, (hidden_size, input_size)).astype(np.float32))
        self.weight_hh = Parameter(np.random.uniform(-lim, lim, (hidden_size, hidden_size)).astype(np.float32))
        if bias:
            self.bias_ih = Parameter(np.zeros(hidden_size, dtype=np.float32))
            self.bias_hh = Parameter(np.zeros(hidden_size, dtype=np.float32))

    def forward(self, x, hidden=None):
        B = x.shape[0]
        h = zeros(B, self.h) if hidden is None else hidden
        z = x @ self.weight_ih.T + h @ self.weight_hh.T
        if self.bias:
            z = z + self.bias_ih + self.bias_hh
        return z.tanh() if self.nonlinearity == "tanh" else z.relu()


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super().__init__()
        self.i, self.h, self.bias = input_size, hidden_size, bias
        lim = 1.0 / np.sqrt(hidden_size)
        self.weight_ih = Parameter(np.random.uniform(-lim, lim, (4 * hidden_size, input_size)).astype(np.float32))
        self.weight_hh = Parameter(np.random.uniform(-lim, lim, (4 * hidden_size, hidden_size)).astype(np.float32))
        if bias:
            self.bias_ih = Parameter(np.zeros(4 * hidden_size, dtype=np.float32))
            self.bias_hh = Parameter(np.zeros(4 * hidden_size, dtype=np.float32))

    def forward(self, x, state=None):
        B = x.shape[0]
        if state is None:
            h, c = zeros(B, self.h), zeros(B, self.h)
        else:
            h, c = state
        gates = x @ self.weight_ih.T + h @ self.weight_hh.T
        if self.bias:
            gates = gates + self.bias_ih + self.bias_hh
        H = self.h
        i = slice_last(gates, 0, H).sigmoid()
        f = slice_last(gates, H, 2 * H).sigmoid()
        g = slice_last(gates, 2 * H, 3 * H).tanh()
        o = slice_last(gates, 3 * H, 4 * H).sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
        return h, (h, c)


class GRUCell(Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super().__init__()
        self.i, self.h, self.bias = input_size, hidden_size, bias
        lim = 1.0 / np.sqrt(hidden_size)
        self.weight_ih = Parameter(np.random.uniform(-lim, lim, (3 * hidden_size, input_size)).astype(np.float32))
        self.weight_hh = Parameter(np.random.uniform(-lim, lim, (3 * hidden_size, hidden_size)).astype(np.float32))
        self.weight_hn = Parameter(np.random.uniform(-lim, lim, (hidden_size, hidden_size)).astype(np.float32))
        if bias:
            self.bias_ih = Parameter(np.zeros(3 * hidden_size, dtype=np.float32))
            self.bias_hh = Parameter(np.zeros(3 * hidden_size, dtype=np.float32))

    def forward(self, x, hidden=None):
        B = x.shape[0]
        h = zeros(B, self.h) if hidden is None else hidden
        gates = x @ self.weight_ih.T + h @ self.weight_hh.T
        if self.bias:
            gates = gates + self.bias_ih + self.bias_hh
        H = self.h
        r = slice_last(gates, 0, H).sigmoid()
        z = slice_last(gates, H, 2 * H).sigmoid()
        n = slice_last(gates, 2 * H, 3 * H) + (r * h) @ self.weight_hn.T
        n = n.tanh()
        return (1 - z) * h + z * n


class _Recurrent(Module):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell

    def forward(self, seq, state=None):
        # seq: (T, B, input)
        outs = []
        for t in range(seq.shape[0]):
            x_t = _slice_dim(seq, 0, t, t + 1).squeeze(0)
            out = self.cell(x_t, state)
            if isinstance(out, tuple):
                h, state = out
            else:
                h = out
                state = h
            outs.append(h)
        return stack(outs, dim=0), state


class RNN(_Recurrent):
    def __init__(self, input_size, hidden_size, **kw):
        super().__init__(RNNCell(input_size, hidden_size, **kw))


class LSTM(_Recurrent):
    def __init__(self, input_size, hidden_size, **kw):
        super().__init__(LSTMCell(input_size, hidden_size, **kw))


class GRU(_Recurrent):
    def __init__(self, input_size, hidden_size, **kw):
        super().__init__(GRUCell(input_size, hidden_size, **kw))
