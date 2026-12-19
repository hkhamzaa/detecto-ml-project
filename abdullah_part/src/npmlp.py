import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def relu(z):
    return np.maximum(z, 0)


def sigm(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class NpMlp(ClassifierMixin, BaseEstimator):
    def __init__(self, h=32, lam=1e-3, lr=1e-2, ep=300, seed=42):
        self.h, self.lam, self.lr, self.ep, self.seed = h, lam, lr, ep, seed

    def _init(self, d):
        rng = np.random.RandomState(self.seed)
        self.W1 = rng.randn(d, self.h) * np.sqrt(2 / d)
        self.b1 = np.zeros(self.h)
        self.W2 = rng.randn(self.h, 1) * np.sqrt(1 / self.h)
        self.b2 = np.zeros(1)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        return z1, a1, sigm(z2).ravel()

    def loss(self, X, y):
        _, _, p = self.forward(X)
        p = np.clip(p, 1e-9, 1 - 1e-9)
        bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return bce + 0.5 * self.lam * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))

    def grads(self, X, y):
        n = len(y)
        z1, a1, p = self.forward(X)
        dz2 = (p - y)[:, None] / n
        gW2 = a1.T @ dz2 + self.lam * self.W2
        gb2 = dz2.sum(0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1 = X.T @ dz1 + self.lam * self.W1
        gb1 = dz1.sum(0)
        return [gW1, gb1, gW2, gb2]

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.classes_ = np.array([0, 1])
        self._init(X.shape[1])
        ps = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in ps]
        v = [np.zeros_like(p) for p in ps]
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        self.hist_ = []
        for t in range(1, self.ep + 1):
            g = self.grads(X, y)
            for i, p in enumerate(ps):
                m[i] = b1_ * m[i] + (1 - b1_) * g[i]
                v[i] = b2_ * v[i] + (1 - b2_) * g[i] ** 2
                p -= self.lr * (m[i] / (1 - b1_ ** t)) / (np.sqrt(v[i] / (1 - b2_ ** t)) + eps)
            if t % 10 == 0:
                self.hist_.append(self.loss(X, y))
        return self

    def predict_proba(self, X):
        p = self.forward(np.asarray(X, float))[2]
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def grad_check(seed=0, n=20, d=6, h=5, e=1e-5):
    rng = np.random.RandomState(seed)
    X, y = rng.randn(n, d), (rng.rand(n) > 0.5).astype(float)
    net = NpMlp(h=h, lam=0.1, seed=seed)
    net._init(d)
    ana = net.grads(X, y)
    out = []
    for nm, P, G in zip(['W1', 'b1', 'W2', 'b2'], [net.W1, net.b1, net.W2, net.b2], ana):
        num = np.zeros_like(P)
        it = np.nditer(P, flags=['multi_index'])
        for _ in it:
            ix = it.multi_index
            o = P[ix]
            P[ix] = o + e; lp = net.loss(X, y)
            P[ix] = o - e; lm = net.loss(X, y)
            P[ix] = o
            num[ix] = (lp - lm) / (2 * e)
        rel = np.linalg.norm(num - G) / (np.linalg.norm(num) + np.linalg.norm(G) + 1e-12)
        out.append((nm, rel))
    return out
