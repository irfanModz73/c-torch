# c-torch

Library deep learning mini, dan di rancang seperti pyTorch tapi tetap bisa digunakan di perangkat dengan resource terbatas, maupun HP

Autograd dan backward diimplementasikan secara manual, dengan base `float32` dan friendly cpu

## Contoh

```python
import c_torch as T

x = T.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
W = T.tensor([[0.5], [-0.2]], requires_grad=True)

y = (x @ W).relu()
y.backward()

print(x.grad)
print(W.grad)
```

## Fitur

### Tensor & Autograd

- Pembuatan tensor: `tensor`, `zeros`, `ones`, `randn`, `full`, `arange`, `linspace`, `eye`
- Tensor pendukung: `zeros_like`, `ones_like`, `randn_like`
- Operasi tensor: `cat`, `stack`, `where`, `gather`, `embedding`
- Operasi aritmatika: `+`, `-`, `*`, `/`, `@`, `**`
- Perbandingan: `<`, `>`, `==`, `<=`, `>=`
- Operasi `maximum`, `minimum` dan negasi

Manipulasi bentuk:

`shape`, `T`, `transpose`, `reshape`, `view`, `flatten`, `unsqueeze`, `squeeze`, `permute`, `expand`, `repeat`, `index_select`, `split`, `chunk`

Operasi reduksi:

`sum`, `mean`, `max`, `min`, `var`, `std`, `prod`, `cumsum`, `argmax`, `argmin`, `topk`, `sort`

Aktivasi:

`relu`, `sigmoid`, `tanh`, `exp`, `log`, `softmax`, `log_softmax`

Operasi lainnya:

`abs`, `sqrt`, `sign`, `clamp`, `clamp_min`, `clamp_max`, `round`, `floor`, `ceil`, `frac`, `fmod`, `lerp`, `cross`, `dot`, `trace`, `diagonal`, `flip`, `roll`, `repeat_interleave`, `take`, `masked_select`, `nonzero`, `isnan`, `isfinite`, `nan_to_num`, `argsort`, `kthvalue`, `median`, `index_fill`, `index_copy`, `masked_fill`, `detach`, `clone`, `copy_`, `requires_grad_`

Operasi tensor tambahan:

`tril`, `triu`, `diag`, `diagflat`, `meshgrid`, `hstack`, `vstack`, `dstack`, `broadcast_tensors`, `tril_indices`, `triu_indices`

Autograd:

- `.backward()` dengan topological sort
- `.grad`
- `.zero_grad()`
- `requires_grad`
- `with T.no_grad(): ...`

### `T.nn` — Neural Network

**Layer dasar**

`Module`, `Parameter`, `ModuleList`, `Linear`, `Bilinear`, `Sequential`

**Convolution**

`Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose2d`

**Pooling**

`MaxPool1d`, `MaxPool2d`, `MaxPool3d`

`AvgPool1d`, `AvgPool2d`, `AvgPool3d`

`AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `LPPool2d`

**Normalization**

`BatchNorm1d`, `BatchNorm2d`, `BatchNorm3d`

`LayerNorm`, `GroupNorm`

`InstanceNorm1d`, `InstanceNorm2d`, `InstanceNorm3d`

`LocalResponseNorm`

**Activation**

`ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `ELU`, `SELU`, `LeakyReLU`, `Hardtanh`, `Hardshrink`, `Softshrink`, `Softsign`, `Tanhshrink`, `Softplus`, `LogSigmoid`, `PReLU`, `Threshold`, `GLU`, `Softmax`, `LogSoftmax`

**Layer tambahan**

`PixelShuffle`, `PixelUnshuffle`, `Upsample`, `Unflatten`, `ConstantPad2d`, `ZeroPad2d`, `Dropout`, `Embedding`, `Identity`, `Flatten`

**Attention & Transformer**

`MultiheadAttention`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerDecoder`, `Transformer`

**RNN**

`RNN`, `LSTM`, `GRU`

Cell:

`RNNCell`, `LSTMCell`, `GRUCell`

### Loss Function

Tersedia melalui `T.nn` dan `T.F`.

**Loss module**

`MSELoss`, `L1Loss`, `CrossEntropyLoss`, `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss`, `KLDivLoss`, `SmoothL1Loss`, `HuberLoss`, `HingeLoss`, `TripletMarginLoss`, `PoissonNLLLoss`, `SoftMarginLoss`, `MultiMarginLoss`, `CosineEmbeddingLoss`, `MarginRankingLoss`, `GaussianNLLLoss`

**Fungsi loss**

`cross_entropy`, `mse_loss`, `nll_loss`, `binary_cross_entropy`, `kl_div`, `smooth_l1_loss`, `huber_loss`, `hinge_loss`, `triplet_margin_loss`, `poisson_nll_loss`, `soft_margin_loss`, `multi_margin_loss`, `cosine_embedding_loss`, `margin_ranking_loss`, `gaussian_nll_loss`

**Fungsi tambahan**

`one_hot`, `pad`, `normalize`, `cosine_similarity`, `pairwise_distance`, `interpolate`

`conv1d`, `conv2d`, `conv3d`, `conv_transpose2d`

`max_pool1d`, `max_pool2d`, `max_pool3d`

`avg_pool1d`, `avg_pool2d`, `avg_pool3d`

`adaptive_avg_pool2d`, `adaptive_max_pool2d`, `lp_pool2d`

`unfold`, `fold`, `pixel_shuffle`, `pixel_unshuffle`

`batch_norm`, `layer_norm`, `local_response_norm`, `dropout`, `softmax`, `log_softmax`

Aktivasi tambahan:

`silu`, `gelu`, `elu`, `selu`, `leaky_relu`, `relu6`, `hardtanh`, `hardshrink`, `softshrink`, `softsign`, `tanhshrink`, `softplus`, `logsigmoid`, `prelu`, `threshold`, `glu`

### `T.optim` — Optimizer

- `SGD` (momentum)
- `Adagrad`
- `RMSprop`
- `Adam`
- `AdamW`
- `NAdam`
- `RAdam`
- `ASGD`

**Scheduler**

`StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LambdaLR`, `PolynomialLR`, `OneCycleLR`, `SequentialLR`, `ChainedScheduler`, `ReduceLROnPlateau`

### `T.nn.init` — Initialization

`zeros_`, `ones_`, `constant_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`

### `T.utils`

- `save` / `load` (alias `T.save` / `T.load`)
- `state_dict` / `load_state_dict`
- `Dataset`
- `DataLoader`
- `TensorDataset`
- `random_split`
- `clip_grad_norm_`
- `clip_grad_value_`

---

## Contoh Penggunaan

### Training Model

```python
import numpy as np // optional 
import c_torch as T

model = T.nn.Sequential(
    T.nn.Linear(4, 8),
    T.nn.ReLU(),
    T.nn.Linear(8, 2)
)

opt = T.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01
)

sched = T.optim.CosineAnnealingLR(
    opt,
    T_max=100
)

X = np.random.randn(32, 4).astype(np.float32)
y = (X[:, 0] > 0).astype(np.int64)

for step in range(100):
    out = model(T.tensor(X))
    loss = T.nn.CrossEntropyLoss()(out, y)

    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
```

### CNN

```python
net = T.nn.Sequential(
    T.nn.Conv2d(1, 4, 3),
    T.nn.ReLU(),
    T.nn.MaxPool2d(2),
    T.nn.Flatten(),
    T.nn.Linear(4 * 2 * 2, 10)
)
```

---

## Pengujian

Smoke test dijalankan melalui:

```bash
cd ~/alya/c-torch # sesuaikan dengan path mu
python3 smoke.py
```

### Hasil training

Pengujian menggunakan 20 step dengan `seed=0`

| Pengujian | Hasil |
|---|---|
| Gradient sanity (smoke) | LOLOS |
| Training loss | `0.6399 → 0.4604` |
| Accuracy | `0.81` |
| Reproducibility | 2x berturut-turut menghasilkan hasil sama |
| Parameter model smoke | 58 |

### Finite-difference gradient check

Perbandingan gradient analytic dengan numeric

| Modul | Analytic | Numeric | Diff |
|---|---:|---:|---:|
| Linear (matmul) | -1.157404 | -1.157761 | 3.57e-04 |
| Conv1d | -1.429731 | -1.429707 | 2.38e-05 |
| Conv2d | +0.532145 | +0.532210 | 6.50e-05 |
| Conv3d | +1.011062 | +1.011074 | 1.17e-05 |
| ConvTranspose2d | +0.221593 | +0.221550 | 4.27e-05 |
| MultiheadAttention | -0.121643 | -0.121593 | 4.92e-05 |
| BatchNorm1d | +0.000000 | +0.000030 | 2.97e-05 |
| BatchNorm2d | -0.000000 | +0.000060 | 5.97e-05 |
| LayerNorm | -1.124609 | -1.124620 | 1.10e-05 |
| GroupNorm | +0.983140 | +0.983238 | 9.85e-05 |
| Embedding | +0.000000 | +0.000000 | 0.00e+00 |
| LSTM | +0.544756 | +0.544757 | 3.58e-07 |
| GRU | +0.008100 | +0.007987 | 1.13e-04 |

### Pengujian modul tambahan

| Pengujian | Hasil |
|---|---|
| Forward + backward modul tambahan | 11/11 LOLOS |
| Optimizer | 8/8 LOLOS |
| Scheduler | 8/8 LOLOS |
| DataLoader | 2 batch |
| Save / Load | LOLOS |
| random_split | `[3,1]` |

Modul tambahan yang diuji mencakup Conv1d, Conv3d, ConvTranspose2d, MaxPool1d/3d, AvgPool1d/3d, Adaptive Pool, LPPool, InstanceNorm2d, PixelShuffle, dan Transformer.

Optimizer yang diuji: SGD, Adam, AdamW, NAdam, RAdam, ASGD, Adagrad, RMSprop.

Scheduler yang diuji: StepLR, ExponentialLR, CosineAnnealingLR, LambdaLR, PolynomialLR, OneCycleLR, SequentialLR, ChainedScheduler.

---

## Batasan

- Khusus CPU
- Base NumPy `float32` 
- Belum mendukung GPU, AMP, atau compiled graph
- Beberapa operasi in-place belum mendukung autograd
- `DataLoader` masih sederhana dan belum mendukung `num_workers` karna target cpu friendly

---

## Thanks to
irfan ( developer ) 
my ortu 
