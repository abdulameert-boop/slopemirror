"""Likelihood-ratio test for each random-slope variance in a linear mixed model with
diagonal random-effects covariance, fitted by profiled maximum likelihood (sigma^2 profiled out).
Model per cluster: y_i = Z_i beta + Z_i b_i + e_i, b_i ~ N(0, sigma^2 diag(psi)), e_i ~ N(0, sigma^2 I).
p-value for H0: psi_k = 0 uses the 50:50 mixture of chi2_0 and chi2_1 (Self & Liang 1987; Stram & Lee 1994)."""
import numpy as np
from scipy import optimize, stats

def suff(D, y):
    S = np.stack([d.T @ d for d in D]); t = np.stack([d.T @ v for d, v in zip(D, y)])
    yy = np.array([v @ v for v in y]); ntot = sum(len(v) for v in y)
    return S, t, yy, ntot

def neg2ll(psi, S, t, yy, ntot):
    g = np.sqrt(psi); q = len(psi)
    A = np.eye(q) + g[None, :, None] * S * g[None, None, :]
    Ainv = np.linalg.inv(A)
    B = g[None, :, None] * Ainv * g[None, None, :]                   # Gamma A^-1 Gamma
    SB = S @ B
    XVX = (S - SB @ S).sum(0)
    XVy = (t - np.einsum('nij,nj->ni', SB, t)).sum(0)
    yVy = (yy - np.einsum('ni,nij,nj->n', t, B, t)).sum()
    beta = np.linalg.solve(XVX, XVy)
    Q = yVy - beta @ XVy
    logdet = np.linalg.slogdet(A)[1].sum()
    return ntot * np.log(Q / ntot) + logdet

def fit(S, t, yy, ntot, free, q, start=None):
    """Maximise over psi >= 0 for components in `free`; others fixed at 0. Returns (-2 loglik, psi, x)."""
    def f(x):
        psi = np.zeros(q); psi[free] = x
        return neg2ll(psi, S, t, yy, ntot)
    best = None
    starts = [np.full(len(free), 0.1)] + ([start] if start is not None else [])
    for x0 in starts:
        r = optimize.minimize(f, x0, method='L-BFGS-B', bounds=[(0.0, 50.0)] * len(free),
                              options=dict(maxiter=500))
        if best is None or r.fun < best.fun:
            best = r
    psi = np.zeros(q); psi[free] = best.x
    return best.fun, psi, best.x

def lrt_pvalues(D, y):
    S, t, yy, ntot = suff(D, y); q = S.shape[1]
    allc = list(range(q))
    full, psi_full, x_full = fit(S, t, yy, ntot, allc, q)
    pv = np.empty(q - 1); boundary = 0
    for k in range(1, q):                                           # slope k (column k)
        free = [c for c in allc if c != k]
        start = np.delete(x_full, k)
        red, _, _ = fit(S, t, yy, ntot, free, q, start)
        stat = max(red - full, 0.0)
        pv[k - 1] = 1.0 if stat < 1e-8 else 0.5 * stats.chi2.sf(stat, 1)
        boundary += psi_full[k] < 1e-6
    return pv, boundary
