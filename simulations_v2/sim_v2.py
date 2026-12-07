"""Simulation study v2 (responds to the ten weaknesses).

Methods
  SM        SlopeMirror, self-normalised, BH, blocked split (package default)
  SM-multi  SlopeMirror with 11 rotated blocked splits, p = 2 x median (Meinshausen et al., 2009), BH
  SM-item   SlopeMirror with a common item split (crossed designs only)
  Swamy-r   heteroscedasticity-robust slope-homogeneity test (Pesaran-Yamagata standardisation), BH
  LRT-het   likelihood-ratio test in the random-coefficient model with participant-specific residual
            variances: theta_i ~ N(beta, G + V_i), V_i = s_i^2 [(D_i'D_i)^-1]_slopes, G diagonal;
            chi-bar-square p-values, BH
Scenarios: see SCEN below.  Output: sim_v2.json
"""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, zlib, time
import numpy as np
from scipy import stats, optimize
from multiprocessing import Pool
import importlib.util
_spec = importlib.util.spec_from_file_location("smpkg", str(_ROOT / 'package' / 'slopemirror' / '__init__.py'),
                                               submodule_search_locations=[str(_ROOT / 'package' / 'slopemirror')])
smpkg = importlib.util.module_from_spec(_spec); sys.modules["smpkg"] = smpkg; _spec.loader.exec_module(smpkg)
select_random_slopes, bh = smpkg.select_random_slopes, smpkg.benjamini_hochberg
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
from fair_swamy import swamy_het
from lrt_full import lrt_full

Q = 0.10

# ---------------------------------------------------------------- heteroscedastic LRT (two-stage exact ML)
def _fits(D, Y, K):
    th, V = [], []
    for X, y in zip(D, Y):
        XtX = X.T @ X; inv = np.linalg.inv(XtX); b = inv @ X.T @ y
        r = y - X @ b; s2 = r @ r / (len(y) - X.shape[1])
        th.append(b[1:K + 1]); V.append(s2 * inv[1:K + 1, 1:K + 1])
    return np.array(th), np.array(V)

def _negll(g, th, V):
    S = V + np.diag(g)[None]                                  # N x K x K
    Si = np.linalg.inv(S)
    A = Si.sum(0); bvec = np.einsum("nij,nj->i", Si, th)
    beta = np.linalg.solve(A, bvec)
    r = th - beta
    quad = np.einsum("ni,nij,nj->", r, Si, r)
    return 0.5 * (np.linalg.slogdet(S)[1].sum() + quad)

def _fit(th, V, fixed_zero=None):
    K = th.shape[1]
    g0 = np.maximum(th.var(0) - V[:, range(K), range(K)].mean(0), 1e-6)
    bounds = [(0.0, None)] * K
    if fixed_zero is not None:
        g0[fixed_zero] = 0.0; bounds[fixed_zero] = (0.0, 0.0)
    res = optimize.minimize(_negll, g0, args=(th, V), method="L-BFGS-B", bounds=bounds)
    return res.fun

def lrt_het(D, Y, K):
    th, V = _fits(D, Y, K)
    full = _fit(th, V)
    p = np.empty(K)
    for k in range(K):
        stat = max(0.0, 2 * (_fit(th, V, k) - full))
        p[k] = 0.5 * stats.chi2.sf(stat, 1) if stat > 0 else 1.0
    return p

# ---------------------------------------------------------------- data generation
def gen(cfg, rng):
    N, K, active = cfg["N"], cfg["K"], cfg["active"]
    ratio = cfg.get("ratio", 0.01); het = cfg.get("het", False); err = cfg.get("err", "normal")
    crossed = cfg.get("crossed", False); lag = cfg.get("lag", False); binary = cfg.get("binary", False)
    n = cfg["n"]
    if crossed:
        Zitem = rng.standard_normal((n, K)); u = rng.normal(0, cfg.get("item_sd", 0.5), n)
    D, Y, H = [], [], []
    for i in range(N):
        sig = np.exp(rng.normal(0, 0.5)) if het else 1.0
        if crossed:
            order = rng.permutation(n)
            if cfg.get("partial"): order = order[: int(0.6 * n)]
            Z = Zitem[order]; ui = u[order]
            H.append(np.array([zlib.crc32(str(int(j)).encode()) % 2 == 0 for j in order]))
        else:
            Z = rng.standard_normal((n, K)); ui = 0.0
        b = np.zeros(K)
        for k in active:
            b[k] = rng.normal(0, np.sqrt(ratio)) * (0.03 if binary else 1.0)
        beta = np.full(K, 0.3) * (0.03 if binary else 1.0)
        if err == "t3": e = rng.standard_t(3, n) / np.sqrt(3)
        elif err == "ar1":
            e = np.empty(n); e[0] = rng.standard_normal()
            for t in range(1, n): e[t] = 0.5 * e[t - 1] + np.sqrt(0.75) * rng.standard_normal()
        else: e = rng.standard_normal(n)
        if crossed and cfg.get("partial"): e = e[: len(Z)]
        if binary:
            p = np.clip(0.85 + rng.normal(0, 0.05) + Z @ (beta + b), 0.02, 0.98)
            y = (rng.random(n) < p).astype(float)
        else:
            y = rng.normal(0, 0.5) + Z @ (beta + b) + ui + sig * e
        X = np.column_stack([np.ones(len(Z)), Z])
        if lag:                                              # lagged response as an extra candidate column
            ylag = np.r_[y.mean(), y[:-1]]
            X = np.column_stack([np.ones(n), ylag, Z]);
        D.append(X); Y.append(y)
    return D, Y, (H if crossed else None)

def fdr_power(sel, active):
    s = set(np.where(sel)[0]); a = set(active)
    return len(s - a) / max(1, len(s)), (len(s & a) / len(a) if a else np.nan), float(len(s - a) > 0)

def job(args):
    name, cfg, rep = args
    rng = np.random.default_rng(zlib.crc32(f"{name}-{rep}".encode()))
    D, Y, H = gen(cfg, rng)
    K = D[0].shape[1] - 1
    active = [a + (1 if cfg.get("lag") else 0) for a in cfg["active"]]
    out = {}
    for m in cfg["methods"]:
        if m == "SM": sel = select_random_slopes(D, Y, K, q=Q, seed=rep).selected
        elif m == "SM-design": sel = select_random_slopes(D, Y, K, q=Q, seed=rep, weights="design").selected
        elif m == "SM-inter": sel = select_random_slopes(D, Y, K, q=Q, seed=rep, split="interleave").selected
        elif m == "SM-multi": sel = select_random_slopes(D, Y, K, q=Q, seed=rep, n_splits=11, aggregate="median").selected
        elif m == "SM-item": sel = select_random_slopes(D, Y, K, q=Q, seed=rep, halves=H).selected
        elif m == "Swamy-r": sel = bh(swamy_het(D, Y), Q)
        elif m == "LRT-het": sel = bh(lrt_het(D, Y, K), Q)
        elif m == "LRT-full": sel = bh(lrt_full(D, Y, K), Q)
        out[m] = fdr_power(sel, active) + (sel.astype(float).tolist(),)
    return name, out

ALL = ["SM", "SM-design", "SM-multi", "Swamy-r", "LRT-het", "LRT-full"]
SCEN = {
    "1 Baseline":                         dict(N=100, n=64, K=10, active=[0, 1, 2], methods=ALL),
    "2 Between-participant heterosc.":    dict(N=100, n=64, K=10, active=[0, 1, 2], het=True, methods=ALL),
    "3 Global null, between heterosc.":   dict(N=100, n=64, K=10, active=[], het=True, methods=ALL),
    "4 Global null, t3 errors":           dict(N=100, n=64, K=10, active=[], err="t3", methods=ALL),
    "5 Crossed items, global null":       dict(N=60, n=128, K=5, active=[], crossed=True, item_sd=0.5,
                                               methods=["SM", "SM-design", "SM-item", "Swamy-r", "LRT-het", "LRT-full"]),
    "6 Crossed items, 2 active":          dict(N=60, n=128, K=5, active=[0, 1], crossed=True, item_sd=0.5, ratio=0.005,
                                               methods=["SM", "SM-design", "SM-item", "Swamy-r", "LRT-het", "LRT-full"]),
    "7 Crossed items, null, heterosc.":   dict(N=60, n=128, K=5, active=[], crossed=True, item_sd=0.5, het=True,
                                               methods=["SM", "SM-item", "Swamy-r", "LRT-het", "LRT-full"]),
    "7b Partially crossed (60% of items each), null": dict(N=60, n=128, K=5, active=[], crossed=True, partial=True,
                                               item_sd=0.5, methods=["SM", "SM-item", "Swamy-r", "LRT-full"]),
    "8 AR(1) + lagged RT, global null":   dict(N=100, n=128, K=3, active=[], err="ar1", lag=True,
                                               methods=["SM", "Swamy-r", "LRT-full"]),
    "9 Accuracy (0/1), global null":      dict(N=100, n=128, K=5, active=[], binary=True, methods=["SM", "Swamy-r", "LRT-full"]),
    "10 Accuracy (0/1), 2 active":        dict(N=100, n=128, K=5, active=[0, 1], binary=True, ratio=1.0,
                                               methods=["SM", "Swamy-r", "LRT-full"]),
}

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    only = sys.argv[2:] if len(sys.argv) > 2 else list(SCEN)
    t0 = time.time(); res = {}
    tasks = [(nm, SCEN[nm], r) for nm in only for r in range(reps)]
    with Pool(2) as pool:
        for nm, out in pool.imap_unordered(job, tasks, chunksize=4):
            d = res.setdefault(nm, {})
            for m, (f, pw, anyfp, sel) in out.items():
                e = d.setdefault(m, dict(fdr=[], power=[], fwer=[], sel=[]))
                e["fdr"].append(f); e["power"].append(pw); e["fwer"].append(anyfp); e["sel"].append(sel)
    summ = {}
    for nm, d in res.items():
        summ[nm] = {m: dict(fdr=round(float(np.mean(e["fdr"])), 3),
                            power=(None if np.all(np.isnan(e["power"])) else round(float(np.nanmean(e["power"])), 3)),
                            per_slope=np.round(np.mean(e["sel"], 0), 3).tolist(), reps=len(e["fdr"]))
                    for m, e in d.items()}
        print(nm, json.dumps(summ[nm]), flush=True)
    try:
        old = json.load(open(str(_HERE / 'sim_v2.json')))
    except Exception:
        old = {}
    old.update(summ); json.dump(old, open(str(_HERE / 'sim_v2.json'), "w"), indent=1)
    print("seconds", round(time.time() - t0))
