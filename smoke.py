"""Smoke test c-torch: gradient check + latih 20 step."""
import c_torch as T

np = T.numpy
np.random.seed(0)

# ---------- 1. gradient check
x = T.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
W = T.tensor([[0.5, -0.2], [0.1, 0.3]], requires_grad=True)
y = ((x @ W).relu() ** 2).sum()
y.backward()

def numeric(t, i, j, eps=1e-3):
    old = t.data[i, j]
    t.data[i, j] = old + eps
    a = ((x @ W).relu() ** 2).sum().item()
    t.data[i, j] = old - eps
    b = ((x @ W).relu() ** 2).sum().item()
    t.data[i, j] = old
    return (a - b) / (2 * eps)

for name, t in [("x", x), ("W", W)]:
    for i in range(2):
        for j in range(2):
            d = abs(t.grad[i, j] - numeric(t, i, j))
            assert d < 5e-3, (name, i, j, d)
print("gradient check LOLOS")

# ---------- 2. tiny training
model = T.nn.Sequential(
    T.nn.Linear(4, 8),
    T.nn.ReLU(),
    T.nn.Linear(8, 2),
)
opt = T.optim.Adam(model.parameters(), lr=1e-2)
X = np.random.randn(32, 4).astype(np.float32)
y = (X[:, 0] > 0).astype(np.int64)

for step in range(1, 21):
    out = model(T.tensor(X))
    loss = T.F.cross_entropy(out, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 5 == 0:
        print(f"step {step:2d} loss {loss.item():.4f}")

acc = (model(T.tensor(X)).data.argmax(1) == y).mean()
print(f"akurasi: {acc:.2f} | params: {sum(p.data.size for p in model.parameters())}")
