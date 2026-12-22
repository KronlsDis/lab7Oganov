import numpy as np


def generate(N, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1, -0.1, N)
    c = rng.uniform(-1, -0.1, N)
    a[0], c[-1] = 0, 0
    b = 2 + np.abs(a) + np.abs(c)
    x = rng.uniform(-1, 1, N)
    d = b*x
    d[1:] += a[1:]*x[:-1]
    d[:-1] += c[:-1]*x[1:]
    return a, b, c, d, x
