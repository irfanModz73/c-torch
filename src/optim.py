"""Optimizer c-torch: SGD & Adam."""
import numpy as np


class Optimizer:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.fill(0.0)

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.v[i] = self.momentum * self.v[i] + p.grad
            p.data -= self.lr * self.v[i]


class Adagrad(Optimizer):
    def __init__(self, params, lr=1e-2, eps=1e-8):
        super().__init__(params, lr)
        self.eps = eps
        self.sum = [np.zeros_like(p.data) for p in params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.sum[i] += p.grad ** 2
            p.data -= self.lr * p.grad / (np.sqrt(self.sum[i]) + self.eps)


class RMSprop(Optimizer):
    def __init__(self, params, lr=1e-3, alpha=0.99, eps=1e-8):
        super().__init__(params, lr)
        self.alpha, self.eps = alpha, eps
        self.avg = [np.zeros_like(p.data) for p in params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.avg[i] = self.alpha * self.avg[i] + (1 - self.alpha) * p.grad ** 2
            p.data -= self.lr * p.grad / (np.sqrt(self.avg[i]) + self.eps)


class _Scheduler:
    def __init__(self, optimizer):
        self.opt = optimizer
        self.step_count = 0

    def step(self):
        self.step_count += 1
        self.opt.lr = self._lr()

    def _lr(self):
        raise NotImplementedError


class StepLR(_Scheduler):
    def __init__(self, optimizer, step_size, gamma=0.1):
        super().__init__(optimizer)
        self.step_size, self.gamma = step_size, gamma
        self.base = optimizer.lr

    def _lr(self):
        return self.base * self.gamma ** (self.step_count // self.step_size)


class ExponentialLR(_Scheduler):
    def __init__(self, optimizer, gamma):
        super().__init__(optimizer)
        self.gamma, self.base = gamma, optimizer.lr

    def _lr(self):
        return self.base * self.gamma ** self.step_count


class CosineAnnealingLR(_Scheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0):
        super().__init__(optimizer)
        import math
        self.T, self.eta_min, self.base = T_max, eta_min, optimizer.lr
        self.math = math

    def _lr(self):
        return self.eta_min + (self.base - self.eta_min) * \
            (1 + self.math.cos(self.math.pi * self.step_count / self.T)) / 2


class LambdaLR(_Scheduler):
    def __init__(self, optimizer, fn):
        super().__init__(optimizer)
        self.fn, self.base = fn, optimizer.lr

    def _lr(self):
        return self.base * self.fn(self.step_count)


class ReduceLROnPlateau:
    def __init__(self, optimizer, mode="min", factor=0.1, patience=10,
                 threshold=1e-4, min_lr=0.0):
        self.opt, self.mode, self.factor = optimizer, mode, factor
        self.patience, self.threshold, self.min_lr = patience, threshold, min_lr
        self.best, self.bad = None, 0

    def step(self, metric):
        if self.best is None:
            self.best = metric
            return
        better = metric < self.best if self.mode == "min" else metric > self.best
        if better:
            self.best, self.bad = metric, 0
        else:
            self.bad += 1
            if self.bad >= self.patience:
                self.opt.lr = max(self.opt.lr * self.factor, self.min_lr)
                self.bad = 0


class PolynomialLR(_Scheduler):
    def __init__(self, optimizer, total_steps, power=1.0):
        super().__init__(optimizer)
        self.total, self.power, self.base = total_steps, power, optimizer.lr

    def _lr(self):
        return self.base * (1 - min(self.step_count / self.total, 1.0)) ** self.power


class OneCycleLR(_Scheduler):
    def __init__(self, optimizer, max_lr, total_steps=1000, pct_start=0.3, div_factor=25.0):
        super().__init__(optimizer)
        self.max, self.total, self.pct = max_lr, total_steps, pct_start
        self.init = max_lr / div_factor
        self.base = optimizer.lr

    def _lr(self):
        up = int(self.total * self.pct)
        if self.step_count < up:
            return self.init + (self.max - self.init) * self.step_count / max(up, 1)
        down = self.total - up
        return self.init + (self.max - self.init) * (1 - (self.step_count - up) / max(down, 1))


class SequentialLR(_Scheduler):
    def __init__(self, optimizer, schedulers, milestones):
        super().__init__(optimizer)
        self.schedulers, self.milestones = schedulers, milestones
        self.base = optimizer.lr

    def step(self):
        self.step_count += 1
        idx = sum(self.step_count >= m for m in self.milestones)
        s = self.schedulers[min(idx, len(self.schedulers) - 1)]
        s.step()
        self.opt.lr = s.opt.lr


class ChainedScheduler(_Scheduler):
    def __init__(self, optimizer, schedulers):
        super().__init__(optimizer)
        self.schedulers = list(schedulers)

    def step(self):
        self.step_count += 1
        for s in self.schedulers:
            s.step()
        self.opt.lr = self.schedulers[-1].opt.lr


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.wd = eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * p.grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * p.grad ** 2
            mhat = self.m[i] / c1
            vhat = self.v[i] / c2
            if self.wd:
                p.data -= self.lr * self.wd * p.data
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class AdamW(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps, weight_decay=0.0)
        self.decay = weight_decay

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            p.data -= self.lr * self.decay * p.data
        super().step()


class NAdam(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, momentum_decay=0.004):
        super().__init__(params, lr, betas, eps, weight_decay)
        self.mdc = momentum_decay

    def step(self):
        self.t += 1
        b1, b2 = self.b1, self.b2
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        mu = b1 * (1 - 0.5 * 0.5 ** (self.t * self.mdc))
        mu_next = b1 * (1 - 0.5 * 0.5 ** ((self.t + 1) * self.mdc))
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mhat = self.m[i] / c1
            vhat = self.v[i] / c2
            mhat = mu_next * mhat + (1 - mu) * g / max(c1, 1e-12)
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class RAdam(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr, betas, eps, weight_decay)
        self.b2_inf = 2 / (1 - betas[1]) - 1

    def step(self):
        self.t += 1
        b1, b2 = self.b1, self.b2
        c1 = 1 - b1 ** self.t
        c2 = 1 - b2 ** self.t
        s = self.b2_inf - 2 * self.t * b2 ** self.t / c2
        rect = np.sqrt(max(s - 4, 0.0) / max((self.b2_inf - 2) * (self.b2_inf - 4), 1e-12)) if s > 4 else 1.0
        step_size = self.lr * rect
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mhat = self.m[i] / c1
            vhat = np.sqrt(self.v[i] / c2) + self.eps
            p.data -= step_size * mhat / vhat


class ASGD(Optimizer):
    def __init__(self, params, lr=1e-2, lambd=1e-4, alpha=0.75, t0=1e6):
        super().__init__(params, lr)
        self.lambd, self.alpha, self.t0 = lambd, alpha, t0
        self.ax = [p.data.copy() for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        eta = self.lr / (1 + self.lambd * self.lr * self.t) ** self.alpha
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            p.data -= eta * p.grad
            if self.t > self.t0:
                self.ax[i] += eta * (p.data - self.ax[i])
                p.data = self.ax[i].copy()
