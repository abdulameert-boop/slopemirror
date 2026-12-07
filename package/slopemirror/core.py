"""SlopeMirror: selecting random slopes in linear mixed models with false discovery rate control.

The method builds, for every candidate random slope k, a cross-fitted statistic from two conditionally
independent copies of each cluster's data. Under H0k (the slope's variance is zero) the statistic is
exactly symmetric about zero; under the alternative its mean is proportional to the slope variance.

Main entry point: :func:`select_random_slopes`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

__all__ = ["SlopeMirrorResult", "select_random_slopes", "cross_fitted_statistics",
           "benjamini_hochberg", "benjamini_yekutieli", "knockoff_plus"]


# ----------------------------------------------------------------------------- utilities
def _ols(D: np.ndarray, y: np.ndarray):
    G = np.linalg.inv(D.T @ D)
    theta = G @ D.T @ y
    resid = y - D @ theta
    return theta, np.diag(G), float(resid @ resid), len(y) - D.shape[1]


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean selection vector of the Benjamini-Hochberg step-up procedure at level q."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    ok = np.where(p[order] <= q * np.arange(1, m + 1) / m)[0]
    sel = np.zeros(m, bool)
    if len(ok):
        sel[order[: ok.max() + 1]] = True
    return sel


def benjamini_yekutieli(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Yekutieli procedure: FDR control under arbitrary dependence."""
    m = len(p)
    return benjamini_hochberg(p, q / np.sum(1.0 / np.arange(1, m + 1)))


def knockoff_plus(W: np.ndarray, q: float) -> np.ndarray:
    """knockoff+ threshold of Barber & Candes (2015) applied to symmetric statistics W."""
    W = np.asarray(W, float)
    for t in np.sort(np.abs(W[W != 0])):
        if (1 + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return W >= t
    return np.zeros(len(W), bool)


# ----------------------------------------------------------------------------- core statistic
@dataclass
class SlopeMirrorResult:
    names: list
    Z: np.ndarray                 # self-normalised statistics (asymptotically N(0,1) under H0)
    p_selfnorm: np.ndarray        # one-sided p-values from Z (default mode)
    p_gauss: np.ndarray           # conditional p-values (t reference; exact only if sigma^2 were known)
    W: np.ndarray                 # standardised statistics for the knockoff+ threshold
    variance: np.ndarray          # unbiased estimates of the slope variances
    selected: np.ndarray          # selection of the chosen mode
    mode: str
    q: float
    n_clusters: int
    info: dict = field(default_factory=dict)

    def summary(self) -> str:
        st = (self.info or {}).get("stability")
        rows = [f"{'slope':>16} {'Z':>8} {'p':>9} {'variance':>11} {'selected':>9}" + (f" {'stability':>10}" if st is not None else "")]
        for k, nm in enumerate(self.names):
            p = self.p_selfnorm[k] if self.mode != "gauss" else self.p_gauss[k]
            rows.append(f"{nm:>16} {self.Z[k]:8.2f} {p:9.2g} {self.variance[k]:11.3g} {str(bool(self.selected[k])):>9}"
                        + (f" {st[k]:10.2f}" if st is not None else ""))
        return (f"SlopeMirror: N = {self.n_clusters} clusters, mode = {self.mode}, q = {self.q}\n" + "\n".join(rows))


def _split_indices(n: int, how: str, rng: np.random.Generator):
    idx = np.arange(n)
    if how == "interleave":
        off = int(rng.integers(2)); return idx[off::2], idx[1 - off::2]
    if how == "block":
        return idx[: n // 2], idx[n // 2:]
    if how == "random":
        p = rng.permutation(n); return np.sort(p[: n // 2]), np.sort(p[n // 2:])
    if how == "rotate":                      # blocked split after a random cyclic shift: two contiguous arcs
        r = int(rng.integers(n)); arc = (idx - r) % n
        return idx[arc < n // 2], idx[arc >= n // 2]
    raise ValueError("split must be 'block', 'rotate', 'interleave' or 'random'")


def cross_fitted_statistics(designs: Sequence[np.ndarray], responses: Sequence[np.ndarray], K: int,
                            split: str = "block", rng: np.random.Generator | None = None,
                            halves: Sequence[np.ndarray] | None = None, weights: str = "precision") -> dict:
    """Compute the cross-fitted statistics for the first K slope columns.

    designs[i] is the n_i x d design of cluster i, ordered in time, with column 0 the intercept,
    columns 1..K the candidate random slopes and any further columns within-cluster nuisance covariates.
    Every column must be a function of the design only (never of the response: strict exogeneity).
    halves: optional list of boolean arrays (True = first copy), one per cluster, overriding `split`.
    weights: 'precision' (default) uses the error variance estimated from the SECOND copy's residuals,
             w_i ~ 1/((tau + s2_i a1)(tau + s2_i a2)) and pi1_i ~ 1/(tau + s2_i a1), where tau is a moment
             estimate of the slope variance from copy 2 alone. Being functions of copy 2 only, they keep the
             exact null symmetry and gain power when error variances differ between clusters.
             'design' uses w_i ~ 1/(a1 a2) (design only).
    Use it for an item split that is common to all participants in crossed designs.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = len(designs)
    th1 = np.empty((N, K)); th2 = np.empty((N, K)); a1 = np.empty((N, K)); a2 = np.empty((N, K))
    s2c = np.empty(N)
    rss = 0.0; dof = 0
    for i, (D, y) in enumerate(zip(designs, responses)):
        if halves is not None:
            h = np.asarray(halves[i], bool); i1, i2 = np.where(h)[0], np.where(~h)[0]
        else:
            i1, i2 = _split_indices(len(y), split, rng)
        for m, (part, store_th, store_a) in enumerate(((i1, th1, a1), (i2, th2, a2))):
            t, g, r, f = _ols(D[part], y[part])
            store_th[i], store_a[i] = t[1:K + 1], g[1:K + 1]
            rss += r; dof += f
            if m == 1:
                s2c[i] = max(r / max(f, 1), 1e-12)          # copy-2 residual variance of cluster i
    s2 = rss / dof
    if weights == "precision":                                   # functions of copy 2 (and design) only
        s2c = np.maximum(s2c, 0.05 * np.median(s2c))            # floor: e.g. an all-correct half in accuracy data
        dfc = max(1.0, dof / (2.0 * N))                         # residual df per half (average)
        m = s2c.mean(); vs = s2c.var()
        lam = 0.0 if vs <= 0 else max(0.0, 1.0 - (2.0 * m * m / dfc) / vs)   # shrink toward the pooled value
        sc = (lam * s2c + (1.0 - lam) * m)[:, None]             # (James-Stein type; copy 2 only)
        v1, v2 = sc * a1, sc * a2                                # estimated sampling variances
        pr = 1.0 / v2; m2 = (pr * th2).sum(0) / pr.sum(0)       # slope-variance pilot from copy 2 only
        tau = np.maximum(0.0, ((th2 - m2) ** 2).mean(0) - v2.mean(0))
        w = 1.0 / ((tau + v1) * (tau + v2)); w = w / w.sum(0)
        p1 = 1.0 / (tau + v1); p1 = p1 / p1.sum(0)
    else:
        w = 1.0 / (a1 * a2); w = w / w.sum(0)                   # design-only weights
        p1 = (1.0 / a1) / (1.0 / a1).sum(0)                      # centring weights, copy 1
    p2 = w                                                       # centring weights, copy 2 (needed by Thm A.7)
    u1 = th1 - (p1 * th1).sum(0); u2 = th2 - (p2 * th2).sum(0)
    x = w * u1 * u2
    T = x.sum(0)
    Z = T / np.sqrt((x ** 2).sum(0))
    W = T / np.sqrt((w ** 2 * a1 * a2 * (s2c[:, None] ** 2 if weights == "precision" else 1.0)).sum(0))  # scale only
    p_gauss = np.empty(K)
    for k in range(K):
        C = np.eye(N) - np.outer(np.ones(N), p1[:, k])
        Om = C @ np.diag(s2 * a1[:, k]) @ C.T
        aa = w[:, k] * u2[:, k]
        p_gauss[k] = stats.t.sf(T[k] / np.sqrt(aa @ Om @ aa), dof)   # t_dof: sigma^2 is estimated
    const = np.maximum(1.0 - (w ** 2).sum(0), 1e-12)                                # Prop. A.4 with pi2 = w: E T = sigma_k^2 (1 - sum w^2)
    return dict(T=T, Z=Z, W=W, p_selfnorm=stats.norm.sf(Z), p_gauss=p_gauss,
                variance=T / const, sigma2=s2)


def multifold_statistics(designs: Sequence[np.ndarray], responses: Sequence[np.ndarray], K: int, M: int = 4) -> dict:
    """Multi-block (U-statistic) version with cross-fitted weights.

    Each cluster's trials are cut into M contiguous blocks and the slope is estimated in every block. For every pair
    of blocks (m, l), the weights, the centring weights and the slope-variance pilot are computed ONLY from the other
    M - 2 blocks, so that under H0 the pair term w_i^(ml) u_i^(m) u_i^(l) has conditional mean zero given those
    blocks, for any error distribution (Proposition 10). The M(M-1)/2 pair terms are averaged within cluster and the
    statistic is self-normalised over clusters. Valid asymptotically in N; needs M >= 4."""
    N = len(designs)
    th = np.empty((M, N, K)); a = np.empty((M, N, K)); rss = np.empty((M, N)); df = np.empty((M, N))
    for i, (D, y) in enumerate(zip(designs, responses)):
        n = len(y)
        for m in range(M):
            part = np.arange(m * n // M, (m + 1) * n // M)
            t, g, r, f = _ols(D[part], y[part])
            th[m, i], a[m, i], rss[m, i], df[m, i] = t[1:K + 1], g[1:K + 1], r, max(f, 1)
    pairs = [(m, l) for m in range(M) for l in range(m + 1, M)]
    X = np.zeros((N, K)); C = np.zeros(K)
    for m, l in pairs:
        oth = [o for o in range(M) if o not in (m, l)]
        s2 = rss[oth].sum(0) / df[oth].sum(0)                       # residual variance from the other blocks
        s2 = np.maximum(s2, 0.05 * np.median(s2))
        v = s2[:, None] * (a[m] + a[l]) / 2.0
        if len(oth) >= 2:                                           # slope-variance pilot from the other blocks
            co = th[oth] - th[oth].mean(1, keepdims=True)
            tau = np.maximum(0.0, np.mean([(co[x] * co[y]).mean(0) for x in range(len(oth))
                                           for y in range(x + 1, len(oth))], 0))
        else:
            tau = np.zeros(K)
        pi = 1.0 / (tau + v); pi = pi / pi.sum(0)
        w = 1.0 / (tau + v) ** 2; w = w / w.sum(0)
        um = th[m] - (pi * th[m]).sum(0); ul = th[l] - (pi * th[l]).sum(0)
        X += w * um * ul / len(pairs)
        C += (w * (1 - 2 * pi + (pi ** 2).sum(0))).sum(0) / len(pairs)
    T = X.sum(0); Z = T / np.sqrt((X ** 2).sum(0))
    return dict(T=T, Z=Z, W=np.full(K, np.nan), p_selfnorm=stats.norm.sf(Z), p_gauss=np.full(K, np.nan),
                variance=T / np.maximum(C, 1e-12), sigma2=float(np.mean(rss.sum(0) / df.sum(0))))

def select_random_slopes(designs: Sequence[np.ndarray], responses: Sequence[np.ndarray], K: int,
                         names: Iterable[str] | None = None, q: float = 0.1, mode: str = "selfnorm",
                         split: str = "block", seed: int | None = None, n_splits: int = 1,
                         halves: Sequence[np.ndarray] | None = None, weights: str = "precision",
                         aggregate: str = "none", folds="auto") -> SlopeMirrorResult:
    """Select random slopes with FDR control at level q.

    mode: 'selfnorm' (default; no error-variance or homoscedasticity assumption, asymptotic in N),
          'selfnorm-by' (Benjamini-Yekutieli; arbitrary dependence between slopes),
          'gauss' (conditional p-values, exact only if sigma^2 were known; with the estimated
                   sigma^2 a t reference is used, so they are approximate),
          'knockoff' (knockoff+ threshold; exact FDR when the slope block of each half's (D'D)^-1 is
                      diagonal and errors are Gaussian,
                      needs at least about 1/q truly active slopes to select anything).
    split: 'block' (default; first vs second half of each participant's trials in the given order),
           'interleave' (odd vs even trials) or 'random'. With serially correlated trial errors (typical for
           reaction times) and any covariate that is ordered in time (trial number, practice, blocked
           conditions), only 'block' keeps the two halves (nearly) independent; 'interleave' and 'random' can
           then produce false positives at any sample size. With randomised item order all three agree.
    n_splits: if > 1, also run n_splits - 1 extra blocked splits after random cyclic shifts ('rotate') and report
           each slope's selection frequency across splits in result.info['stability'] (a stability diagnostic).
    aggregate: 'none' (default; inference uses the first split, reproducible through `seed`) or 'median'
           (p = min(1, 2 x median p over splits; Meinshausen, Meier & Buehlmann, 2009): valid under any
           dependence between splits but conservative).
    halves: optional explicit halves per cluster (e.g. a common item split in crossed designs).
    folds: 'auto' (default: 4 contiguous blocks when the median cluster has at least 4(2d + 2) trials, 4 blocks are
        more efficient than 2 (about n > 13d, Proposition 10(c)) and the
           self-normalised mode is used, otherwise 2), 2 (exact null symmetry of the statistic), or M > 2
           (U-statistic over all block pairs; more powerful and more robust to serial correlation in our
           simulations; valid asymptotically in N, like the default p-values).
    Clusters with fewer than 2d + 2 observations are dropped (a design-only decision)."""
    rng = np.random.default_rng(seed)
    keep = [i for i, (D, y) in enumerate(zip(designs, responses)) if len(y) >= 2 * D.shape[1] + 2]
    if len(keep) < 10:
        raise ValueError("fewer than 10 clusters satisfy the rank condition n_i >= 2d + 2")
    Ds = [np.asarray(designs[i], float) for i in keep]; Ys = [np.asarray(responses[i], float) for i in keep]
    Hs = [halves[i] for i in keep] if halves is not None else None
    if folds == "auto":
        # 4 contiguous blocks only when they do not cost efficiency: the variance ratio of Proposition 10(c),
        # R(4) = 4(n - 2d)^2 / {6(n - 4d)^2}, is below 1 iff n > about 12.9 d. Otherwise 2 blocks.
        d0 = Ds[0].shape[1]; nmed = float(np.median([len(y) for y in Ys]))
        ok = nmed >= 4 * (2 * d0 + 2) and 4 * (nmed - 2 * d0) ** 2 < 6 * (nmed - 4 * d0) ** 2
        folds = 4 if (halves is None and n_splits == 1 and mode in ("selfnorm", "selfnorm-by") and ok) else 2
    if folds > 2:
        if mode not in ("selfnorm", "selfnorm-by") or halves is not None or n_splits > 1:
            raise ValueError("folds > 2 supports the self-normalised modes with a single blocked split only")
        d = Ds[0].shape[1]
        keep2 = [j for j, Dj in enumerate(Ds) if len(Dj) // folds >= d + 2]
        Ds = [Ds[j] for j in keep2]; Ys = [Ys[j] for j in keep2]; keep = [keep[j] for j in keep2]
    s = (multifold_statistics(Ds, Ys, K, folds) if folds > 2 else
         cross_fitted_statistics(Ds, Ys, K, split, rng, Hs, weights))
    stability = None
    if n_splits > 1:
        if mode not in ("selfnorm", "selfnorm-by"):
            raise ValueError("n_splits > 1 is available for the self-normalised modes only")
        reps = [s] + [cross_fitted_statistics(Ds, Ys, K, "rotate", rng, None, weights) for _ in range(n_splits - 1)]
        P = np.array([r["p_selfnorm"] for r in reps])
        selector = benjamini_hochberg if mode == "selfnorm" else benjamini_yekutieli
        stability = np.mean([selector(pb, q) for pb in P], 0)          # selection frequency over splits
        if aggregate == "median":                                       # Meinshausen et al. (2009): valid, conservative
            s = dict(s); s["p_selfnorm"] = np.minimum(1.0, 2.0 * np.median(P, 0))
    if mode == "selfnorm":
        sel = benjamini_hochberg(s["p_selfnorm"], q)
    elif mode == "selfnorm-by":
        sel = benjamini_yekutieli(s["p_selfnorm"], q)
    elif mode == "gauss":
        sel = benjamini_hochberg(s["p_gauss"], q)
    elif mode == "knockoff":
        sel = knockoff_plus(s["W"], q)
    else:
        raise ValueError("unknown mode")
    names = list(names) if names is not None else [f"slope{k + 1}" for k in range(K)]
    return SlopeMirrorResult(names, s["Z"], s["p_selfnorm"], s["p_gauss"], s["W"], s["variance"], sel,
                             mode, q, len(keep), info=dict(sigma2=s["sigma2"], dropped=len(designs) - len(keep),
                                                   stability=stability, folds=folds))


def designs_from_dataframe(df, subject: str, response: str, slopes: Sequence[str],
                           nuisance: Sequence[str] = (), order: str | None = None, standardise: bool = True,
                           item: str | None = None):
    """Build per-participant design matrices from a long-format data frame (one row per trial).

    Columns in `slopes` are the candidate random slopes (in this order); `nuisance` columns enter every
    participant's regression but are not tested. Rows are sorted by `order` within participant so that the
    default odd/even split follows trial order. All columns must be fixed by the design (never a past response).
    item: if given, also return a common item split (4th element): each item goes to half 1 or 2 by a stable
    hash of its label, identically for all participants. Pass it as `halves=` in crossed designs, where the
    same items are seen by many participants.
    Returns (designs, responses, subject_ids) or (designs, responses, subject_ids, halves)."""
    import pandas as pd
    cols = list(slopes) + list(nuisance)
    d = df.dropna(subset=cols + [response]).copy()
    if standardise:
        for c in cols:
            sd = d[c].std()
            d[c] = (d[c] - d[c].mean()) / (sd if sd > 0 else 1.0)
    if order is not None:
        d = d.sort_values([subject, order])
    designs, responses, ids = [], [], []
    for sid, g in d.groupby(subject, sort=False):
        designs.append(np.column_stack([np.ones(len(g)), g[cols].to_numpy(float)]))
        responses.append(g[response].to_numpy(float)); ids.append(sid)
    if item is None:
        return designs, responses, ids
    import zlib
    halves = [np.array([zlib.crc32(str(v).encode()) % 2 == 0 for v in g[item]]) for _, g in d.groupby(subject, sort=False)]
    return designs, responses, ids, halves
