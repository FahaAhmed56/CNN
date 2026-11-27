"""A tiny CNN and an MLP of similar size, both written from scratch in NumPy (hand-written backprop).

CNN:  8x8 image -> conv 3x3, 8 filters ('same' padding) -> ReLU -> 2x2 max-pool -> 4x4x8 = 128 -> dense -> 10
MLP:  8x8 image -> flatten 64 -> dense 20 -> ReLU -> dense -> 10
"""
import numpy as np


def softmax_xent(logits, y):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(len(y)), y] -= 1
    return loss, p, d / len(y)


def patches(X):
    """im2col: every 3x3 neighbourhood of every pixel, (N, 8, 8) -> (N, 64, 9). Zero padding keeps the size 8x8."""
    Xp = np.pad(X, ((0, 0), (1, 1), (1, 1)))
    return np.stack([Xp[:, i:i + 8, j:j + 8] for i in range(3) for j in range(3)], -1).reshape(len(X), 64, 9)


class CNN:
    def __init__(self, filters=8, seed=0):
        r = np.random.default_rng(seed)
        self.p = {"K": r.normal(0, np.sqrt(2 / 9), (9, filters)), "kb": np.zeros(filters),
                  "W": r.normal(0, np.sqrt(2 / (16 * filters)), (16 * filters, 10)), "b": np.zeros(10)}
        self.F = filters

    def forward(self, X):
        N = len(X)
        self.P = patches(X)                                            # (N, 64, 9)
        self.conv = self.P @ self.p["K"] + self.p["kb"]                # (N, 64, F): each filter's response at each pixel
        self.relu = np.maximum(self.conv, 0).reshape(N, 4, 2, 4, 2, self.F)
        self.pool = self.relu.max((2, 4))                              # (N, 4, 4, F): strongest response in each 2x2 block
        self.flat = self.pool.reshape(N, -1)
        return self.flat @ self.p["W"] + self.p["b"]

    def backward(self, dlogits):
        N = len(dlogits)
        g = {"W": self.flat.T @ dlogits, "b": dlogits.sum(0)}
        dpool = (dlogits @ self.p["W"].T).reshape(N, 4, 1, 4, 1, self.F)
        mask = self.relu == self.pool[:, :, None, :, None, :]           # gradient flows only to the max in each block
        mask = mask / mask.sum((2, 4), keepdims=True)                   # (split evenly on exact ties)
        drelu = (dpool * mask).reshape(N, 64, self.F)
        dconv = drelu * (self.conv > 0)
        g["K"] = np.einsum("npk,npf->kf", self.P, dconv); g["kb"] = dconv.sum((0, 1))
        return g

    def feature_maps(self, X):
        self.forward(X)
        return np.maximum(self.conv, 0).reshape(len(X), 8, 8, self.F)


class MLP:
    def __init__(self, hidden=20, seed=0):
        r = np.random.default_rng(seed)
        self.p = {"W1": r.normal(0, np.sqrt(2 / 64), (64, hidden)), "b1": np.zeros(hidden),
                  "W2": r.normal(0, np.sqrt(2 / hidden), (hidden, 10)), "b2": np.zeros(10)}

    def forward(self, X):
        self.x = X.reshape(len(X), -1)
        self.h = np.maximum(self.x @ self.p["W1"] + self.p["b1"], 0)
        return self.h @ self.p["W2"] + self.p["b2"]

    def backward(self, d):
        g = {"W2": self.h.T @ d, "b2": d.sum(0)}
        dh = (d @ self.p["W2"].T) * (self.h > 0)
        g["W1"] = self.x.T @ dh; g["b1"] = dh.sum(0)
        return g


def n_params(model):
    return sum(v.size for v in model.p.values())


class Adam:
    def __init__(self, params, lr=0.01):
        self.p, self.lr, self.t = params, lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, g):
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]; self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            self.p[k] -= self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
