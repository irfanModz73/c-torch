"""Inisialisasi parameter ala torch.nn.init."""
import numpy as np

from .tensor import Tensor


def _t(p):
    return p.data if isinstance(p, (Tensor,)) else p


def zeros_(p):
    _t(p).fill(0.0)
    return p


def ones_(p):
    _t(p).fill(1.0)
    return p


def constant_(p, val):
    _t(p).fill(val)
    return p


def uniform_(p, a=0.0, b=1.0):
    d = _t(p)
    d[:] = np.random.uniform(a, b, d.shape).astype(np.float32)
    return p


def normal_(p, mean=0.0, std=1.0):
    d = _t(p)
    d[:] = np.random.normal(mean, std, d.shape).astype(np.float32)
    return p


def xavier_uniform_(p, gain=1.0):
    d = _t(p)
    fan_in, fan_out = d.shape[0], np.prod(d.shape[1:])
    lim = gain * np.sqrt(6.0 / (fan_in + fan_out))
    d[:] = np.random.uniform(-lim, lim, d.shape).astype(np.float32)
    return p


def xavier_normal_(p, gain=1.0):
    d = _t(p)
    fan_in, fan_out = d.shape[0], np.prod(d.shape[1:])
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    d[:] = np.random.normal(0, std, d.shape).astype(np.float32)
    return p


def kaiming_uniform_(p, a=0.0, mode="fan_in"):
    d = _t(p)
    fan = np.prod(d.shape[1:]) if mode == "fan_in" else d.shape[0] * np.prod(d.shape[2:])
    gain = np.sqrt(2.0 / (1 + a ** 2))
    lim = gain * np.sqrt(3.0 / fan)
    d[:] = np.random.uniform(-lim, lim, d.shape).astype(np.float32)
    return p


def kaiming_normal_(p, a=0.0, mode="fan_in"):
    d = _t(p)
    fan = np.prod(d.shape[1:]) if mode == "fan_in" else d.shape[0] * np.prod(d.shape[2:])
    gain = np.sqrt(2.0 / (1 + a ** 2))
    std = gain * np.sqrt(1.0 / fan)
    d[:] = np.random.normal(0, std, d.shape).astype(np.float32)
    return p
