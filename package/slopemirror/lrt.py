"""Full maximum-likelihood LRT for H0: G_kk = 0 in the random-coefficient model with participant-specific residual
variances, estimated JOINTLY (not plugged in):
  theta_i | b ~ N(beta + b_i, s_i A_i), b_i ~ N(0, G = diag(g)),  RSS_i ~ s_i chi2_{n_i - d}  (independent),
which is the exact likelihood of an LMM with free per-participant intercepts/nuisance effects, random slopes with a
diagonal covariance and a residual variance per participant (nlme's varIdent(form = ~1 | participant)).
beta is profiled by GLS; (log s_i, g) are optimised with analytic gradients; chi-bar-square p-values."""
import numpy as np
from scipy import optimize, stats

def suff(D, Y, K):
    th, A, rss, df = [], [], [], []
    for X, y in zip(D, Y):
        G = np.linalg.inv(X.T @ X); b = G @ X.T @ y; r = y - X @ b
        th.append(b[1:K + 1]); A.append(G[1:K + 1, 1:K + 1]); rss.append(r @ r); df.append(len(y) - X.shape[1])
    return np.array(th), np.array(A), np.array(rss), np.array(df, float)

def _nll(par, th, A, rss, df, K, fixed):
    N = len(th); eta = par[:N]; g = par[N:].copy()
    if fixed is not None: g[fixed] = 0.0
    s = np.exp(eta)
    S = s[:, None, None] * A + np.diag(g)[None]
    Si = np.linalg.inv(S)
    beta = np.linalg.solve(Si.sum(0), np.einsum("nij,nj->i", Si, th))
    r = th - beta; Sir = np.einsum("nij,nj->ni", Si, r)
    nll = 0.5 * (np.linalg.slogdet(S)[1].sum() + np.einsum("ni,ni->", r, Sir)
                 + (df * eta).sum() + (rss / s).sum())
    # gradients
    trSiA = np.einsum("nij,nji->n", Si, A); qA = np.einsum("ni,nij,nj->n", Sir, A, Sir)
    d_s = 0.5 * (trSiA - qA) + 0.5 * (df / s - rss / s ** 2)
    d_eta = d_s * s
    d_g = 0.5 * (np.einsum("nkk->k", Si) - (Sir ** 2).sum(0))
    if fixed is not None: d_g[fixed] = 0.0
    return nll, np.r_[d_eta, d_g]

def _fit(th, A, rss, df, K, fixed=None):
    N = len(th)
    eta0 = np.log(np.maximum(rss / df, 1e-8))
    g0 = np.maximum(th.var(0) - (np.exp(eta0)[:, None] * A[:, range(K), range(K)]).mean(0), 1e-6)
    if fixed is not None: g0[fixed] = 0.0
    bounds = [(None, None)] * N + [(0.0, None)] * K
    if fixed is not None: bounds[N + fixed] = (0.0, 0.0)
    res = optimize.minimize(_nll, np.r_[eta0, g0], args=(th, A, rss, df, K, fixed), jac=True,
                            method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
    return res.fun

def lrt_full(D, Y, K):
    th, A, rss, df = suff(D, Y, K)
    full = _fit(th, A, rss, df, K)
    p = np.empty(K)
    for k in range(K):
        stat = max(0.0, 2 * (_fit(th, A, rss, df, K, k) - full))
        p[k] = 0.5 * stats.chi2.sf(stat, 1) if stat > 1e-10 else 1.0
    return p


def lrt_select(designs, responses, K, q=0.10):
    """Select random slopes by the full-ML likelihood-ratio test (participant-specific residual variances, diagonal
    slope covariance) followed by Benjamini-Hochberg at level q.

    More powerful than select_random_slopes when trial errors are independent and roughly Gaussian, but it can
    exceed q badly with serially correlated errors or 0/1 responses (paper, Table 2). Returns (selected, p)."""
    from .core import benjamini_hochberg
    p = lrt_full(designs, responses, K)
    return benjamini_hochberg(p, q), p
