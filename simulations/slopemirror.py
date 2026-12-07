"""SlopeMirror: cross-fitted mirror statistics for selecting random slopes with FDR control.
Simulation study (numpy/scipy only)."""
import numpy as np
from scipy import stats
from scipy.linalg import hadamard

# ---------------------------------------------------------------- data
def make_design(kind, n, K, rng):
    if kind == "orth":                       # two orthogonal (Hadamard) halves, n = 2*half
        half = n // 2
        H = hadamard(half).astype(float)[:, : K + 1]
        return np.vstack([H, H])
    z = rng.multivariate_normal(np.zeros(K), 0.7 * np.eye(K) + 0.3, size=n)
    return np.column_stack([np.ones(n), z])

def draw_b(dist, size, sd, rng):
    if sd == 0:
        return np.zeros(size)
    if dist == "normal":
        x = rng.standard_normal(size)
    elif dist == "t3":
        x = rng.standard_t(3, size) / np.sqrt(3.0)
    elif dist == "skew":
        x = rng.exponential(1.0, size) - 1.0
    return sd * x

def draw_eps(kind, n, rng, sig_i=1.0):
    if kind == "normal":
        return sig_i * rng.standard_normal(n)
    if kind == "t3":
        return sig_i * rng.standard_t(3, n) / np.sqrt(3.0)
    if kind == "hetero":                      # variance grows with time inside the cluster
        s = np.sqrt(np.linspace(0.25, 1.75, n))
        return sig_i * s * rng.standard_normal(n)
    if kind == "ar1":
        e = np.empty(n); e[0] = rng.standard_normal()
        for t in range(1, n):
            e[t] = 0.5 * e[t - 1] + np.sqrt(1 - 0.25) * rng.standard_normal()
        return sig_i * e

def gen(N, n, K, active, ratio, design, bdist, edist, cluster_het, rng):
    D, y = [], []
    sd = np.zeros(K + 1); sd[0] = 1.0; sd[1 + np.asarray(active, int)] = np.sqrt(ratio)
    beta = np.r_[0.0, np.ones(K)]
    for i in range(N):
        Di = make_design(design, n, K, rng)
        bi = np.array([draw_b(bdist, 1, s, rng)[0] for s in sd])
        sig_i = np.sqrt(rng.gamma(1.0, 1.0)) if cluster_het else 1.0
        y.append(Di @ (beta + bi) + draw_eps(edist, n, rng, sig_i))
        D.append(Di)
    return D, y

# ---------------------------------------------------------------- method
def ols(D, y):
    G = np.linalg.inv(D.T @ D)
    th = G @ D.T @ y
    r = y - D @ th
    return th, np.diag(G), r @ r, len(y) - D.shape[1]

def two_copies(D, y, version, rng, interleave):
    """Return per-cluster slope estimates from two conditionally independent copies,
    their design-only variances (sigma^2 = 1 units), and the pooled sigma^2 estimate."""
    N = len(D); K = D[0].shape[1] - 1
    th1 = np.empty((N, K)); th2 = np.empty((N, K)); a1 = np.empty((N, K)); a2 = np.empty((N, K))
    rss = 0.0; df = 0
    if version == "S":
        for i in range(N):
            n = len(y[i])
            idx = np.arange(n)
            i1, i2 = (idx[0::2], idx[1::2]) if interleave else (idx[: n // 2], idx[n // 2:])
            t, g, r, f = ols(D[i][i1], y[i][i1]); th1[i], a1[i] = t[1:], g[1:]; rss += r; df += f
            t, g, r, f = ols(D[i][i2], y[i][i2]); th2[i], a2[i] = t[1:], g[1:]; rss += r; df += f
        return th1, th2, a1, a2, rss / df
    fits = [ols(D[i], y[i]) for i in range(N)]
    s2 = sum(f[2] for f in fits) / sum(f[3] for f in fits)
    for i, (t, g, _, _) in enumerate(fits):
        Gfull = np.linalg.inv(D[i].T @ D[i])
        delta = rng.multivariate_normal(np.zeros(len(t)), s2 * Gfull)   # tau = 1
        th1[i] = (t + delta)[1:]; th2[i] = (t - delta)[1:]
        a1[i] = 2 * g[1:]; a2[i] = 2 * g[1:]
    return th1, th2, a1, a2, s2

def mirror_stats(th1, th2, a1, a2):
    w = 1 / (a1 * a2); w = w / w.sum(0)
    p1 = (1 / a1) / (1 / a1).sum(0); p2 = w          # copy-2 centred with the statistic's own weights
    u1 = th1 - (p1 * th1).sum(0); u2 = th2 - (p2 * th2).sum(0)
    T = (w * u1 * u2).sum(0)
    s = np.sqrt((w ** 2 * a1 * a2).sum(0))
    return T / s, T, w, u1, u2, p1

def knockoff_plus(W, q):
    for t in np.sort(np.abs(W[W != 0])):
        if (1 + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return np.where(W >= t)[0]
    return np.array([], int)

def bh(p, q):
    m = len(p); o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, m + 1) / m)[0]
    return o[: ok.max() + 1] if len(ok) else np.array([], int)

def cond_pvalues(T, w, u2, a1, p1, s2):
    N, K = u2.shape; pv = np.empty(K)
    for k in range(K):
        C = np.eye(N) - np.outer(np.ones(N), p1[:, k])
        Om = C @ np.diag(s2 * a1[:, k]) @ C.T
        aa = w[:, k] * u2[:, k]
        pv[k] = stats.norm.sf(T[k] / np.sqrt(aa @ Om @ aa))
    return pv

def swamy(D, y):
    """Classical slope-heterogeneity chi-square test per slope (Swamy 1970), pooled sigma^2."""
    fits = [ols(D[i], y[i]) for i in range(len(D))]
    s2 = sum(f[2] for f in fits) / sum(f[3] for f in fits)
    th = np.array([f[0][1:] for f in fits]); a = np.array([f[1][1:] for f in fits])
    wt = 1 / a; bar = (wt * th).sum(0) / wt.sum(0)
    S = ((th - bar) ** 2 / (s2 * a)).sum(0)
    return stats.chi2.sf(S, len(D) - 1)

# ---------------------------------------------------------------- one replicate
def replicate(cfg, rng):
    D, y = gen(cfg["N"], cfg["n"], cfg["K"], cfg["active"], cfg["ratio"], cfg["design"],
               cfg["bdist"], cfg["edist"], cfg.get("cluster_het", False), rng)
    q = cfg["q"]; act = set(cfg["active"]); out = {}
    for ver in ("S", "F"):
        th1, th2, a1, a2, s2 = two_copies(D, y, ver, rng, cfg.get("interleave", cfg.get("design") != "orth"))  # orth (Hadamard) halves need the block split
        W, T, w, u1, u2, p1 = mirror_stats(th1, th2, a1, a2)
        out[f"W_{ver}"] = W
        out[f"KO_{ver}"] = knockoff_plus(W, q)
        out[f"PV_{ver}"] = bh(cond_pvalues(T, w, u2, a1, p1, s2), q)
        x = w * u1 * u2
        Zsn = x.sum(0) / np.sqrt((x ** 2).sum(0))          # self-normalised, sigma-free
        out[f"SN_{ver}"] = bh(stats.norm.sf(Zsn), q)
    out["Swamy"] = bh(swamy(D, y), q)
    return out, act

def run(cfg, reps, seed=0):
    rng = np.random.default_rng(seed)
    methods = ["KO_S", "KO_F", "PV_S", "PV_F", "SN_S", "SN_F", "Swamy"]
    fdp = {m: [] for m in methods}; tpp = {m: [] for m in methods}; Wnull = []
    for _ in range(reps):
        out, act = replicate(cfg, rng)
        for m in methods:
            sel = set(out[m].tolist())
            fdp[m].append(len(sel - act) / max(1, len(sel)))
            tpp[m].append(len(sel & act) / max(1, len(act)))
        nulls = [k for k in range(cfg["K"]) if k not in act]
        Wnull.extend(out["W_S"][nulls].tolist())
    Wnull = np.array(Wnull)
    res = {m: (np.mean(fdp[m]), np.mean(tpp[m])) for m in methods}
    res["null_pos_frac"] = np.mean(Wnull > 0)
    res["null_sym_ks_p"] = stats.ks_2samp(Wnull, -Wnull).pvalue
    res["mc_se_fdr"] = np.sqrt(0.25 / reps)
    return res
