import numpy as np


def tridiagonal_matrix_algorithm(a, b, c, d):
    N = len(d)
    b = b.copy()
    d = d.copy()
    for n in range(1, N):
        coef = a[n] / b[n-1]
        b[n] -= coef*c[n-1]
        d[n] -= coef*d[n-1]
    x = np.empty(N)
    x[-1] = d[-1]/b[-1]
    for n in range(N-2, -1, -1):
        x[n] = (d[n]-c[n]*x[n+1])/b[n]
    return x


def optimized_tridiagonal_algorithm(a, b, c, d):
    N = len(d)
    p = np.empty(N)
    q = np.empty(N)
    inv = 1/b[0]
    p[0] = c[0]*inv
    q[0] = d[0]*inv
    for n in range(1, N):
        inv = 1/(b[n]-a[n]*p[n-1])
        p[n] = c[n]*inv
        q[n] = (d[n]-a[n]*q[n-1])*inv
    x = np.empty(N)
    x[-1] = q[-1]
    for n in range(N-2, -1, -1):
        x[n] = q[n]-p[n]*x[n+1]
    return x
