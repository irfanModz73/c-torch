"""c-torch — mini autograd library ala PyTorch, murni kode sendiri.

Usage:
    import c_torch as T

    x = T.tensor([[1.0, 2.0]], requires_grad=True)
    y = (x ** 2).sum()
    y.backward()
    print(x.grad)
"""
import numpy as numpy  # diekspos sbg T.numpy — nggak perlu import numpy terpisah

from .tensor import (
    Tensor, tensor, zeros, ones, randn, arange, eye, cat, stack, where,
    gather, embedding, no_grad, zeros_like, ones_like, randn_like,
    full, linspace, slice_last, take_along_axis,
    tril, triu, diag, diagflat, meshgrid, hstack, vstack, dstack,
    broadcast_tensors, tril_indices, triu_indices,
)
from . import functional as F
from . import nn
from . import init
from . import optim
from . import utils

from .functional import *  # noqa: F401,F403  (torch.relu, torch.softmax, ...)
from .utils import (clip_grad_norm_, clip_grad_value_, TensorDataset,
                    random_split, state_dict, load_state_dict)

save = utils.save
load = utils.load

__version__ = "1.0.0"   # dikunci; naik hanya atas perintah user
