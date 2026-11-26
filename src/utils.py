"""Utility c-torch: save/load + Dataset/DataLoader sederhana."""
import pickle

import numpy as np

from .tensor import Tensor


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def state_dict(module):
    """Kumpulkan tensor parameter jadi dict {nama: array}."""
    out = {}
    for name, value in module.__dict__.items():
        if isinstance(value, Tensor):
            out[name] = value.data.copy()
        elif hasattr(value, "parameters"):
            for i, p in enumerate(value.parameters()):
                out[f"{name}.{i}"] = p.data.copy()
    return out


def load_state_dict(module, state):
    params = module.parameters()
    i = 0
    for key in state:
        if i < len(params):
            params[i].data = np.asarray(state[key], dtype=np.float32).copy()
            i += 1
    return module


def clip_grad_norm_(params, max_norm, norm_type=2.0):
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(np.sum(np.abs(p.grad) ** norm_type))
    total = total ** (1 / norm_type)
    if total > max_norm and total > 0:
        s = max_norm / (total + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad *= s
    return total


def clip_grad_value_(params, clip_value):
    for p in params:
        if p.grad is not None:
            p.grad = np.clip(p.grad, -clip_value, clip_value)


class Dataset:
    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, i):
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *tensors):
        self.tensors = tensors

    def __len__(self):
        return len(self.tensors[0])

    def __getitem__(self, i):
        return tuple(t[i] for t in self.tensors)


def random_split(dataset, lengths, seed=None):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dataset))
    out, pos = [], 0
    for n in lengths:
        sub = _Subset(dataset, idx[pos:pos + n])
        out.append(sub)
        pos += n
    return out


class _Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[int(self.indices[i])]



class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=True, seed=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        idx = np.arange(len(self.dataset))
        if self.shuffle:
            self.rng.shuffle(idx)
        for start in range(0, len(idx), self.batch_size):
            batch = [self.dataset[int(i)] for i in idx[start:start + self.batch_size]]
            yield _collate(batch)


def _collate(batch):
    if isinstance(batch[0], (tuple, list)):
        cols = list(zip(*batch))
        return tuple(_collate(list(c)) for c in cols)
    arr = np.asarray([b.data if isinstance(b, Tensor) else b for b in batch])
    return Tensor(arr)
