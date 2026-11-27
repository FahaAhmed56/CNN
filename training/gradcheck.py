"""Compare the hand-written gradients with numerical ones for both networks."""
import numpy as np
from nets import CNN, MLP, softmax_xent

rng = np.random.default_rng(0)
X, y = rng.random((6, 8, 8)), rng.integers(0, 10, 6)
for model in (CNN(filters=3, seed=1), MLP(hidden=7, seed=1)):
    _, _, d = softmax_xent(model.forward(X), y); g = model.backward(d)
    worst = 0
    for k, w in model.p.items():
        for _ in range(10):
            i = tuple(rng.integers(s) for s in w.shape); old = w[i]
            w[i] = old + 1e-5; lp = softmax_xent(model.forward(X), y)[0]
            w[i] = old - 1e-5; lm = softmax_xent(model.forward(X), y)[0]; w[i] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i])))
    print(f"{type(model).__name__}: max relative error {worst:.1e}")
    assert worst < 1e-5
print("gradient check passed ✓")
