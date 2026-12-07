"""Power and validity of multi-fold SlopeMirror and of a full-sample 'leave-out' dispersion test.

LO test (debiased dispersion, the full-data analogue of the cross-product): for each cluster, full-sample OLS
slope theta_i with estimated sampling variance v_i = s_i^2 [(D'D)^-1]_kk; D_i = (theta_i - mean)^2 - v_i (1 - 2 pi_i + sum pi^2)
has mean zero under H0 when v_i is unbiased; Z = sum w D / sqrt(sum w^2 D^2). It needs a correct model of the
within-cluster error covariance (independent errors), unlike the split statistic.
"""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, zlib, importlib.util
import numpy as np
from scipy import stats
from multiprocessing import Pool
_spec = importlib.util.spec_from_file_location("smpkg", str(_ROOT / 'package' / 'slopemirror' / '__init__.py'),
                                               submodule_search_locations=[str(_ROOT / 'package' / 'slopemirror')])
smpkg = importlib.util.module_from_spec(_spec); sys.modules["smpkg"] = smpkg; _spec.loader.exec_module(smpkg)
sel_fn, bh = smpkg.select_random_slopes, smpkg.benjamini_hochberg
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
from fair_swamy import swamy_het
Q = 0.10

def lo_test(D, Y, K):
    th, v = [], []
    for X, y in zip(D, Y):
        G = np.linalg.inv(X.T @ X); b = G @ X.T @ y; r = y - X @ b; s2 = r @ r / (len(y) - X.shape[1])
        th.append(b[1:K + 1]); v.append(s2 * np.diag(G)[1:K + 1])
    th, v = np.array(th), np.array(v)
    pi = 1 / v; pi /= pi.sum(0); w = 1 / v ** 2; w /= w.sum(0)
    c = th - (pi * th).sum(0)
    Dv = c ** 2 - v * (1 - 2 * pi + (pi ** 2).sum(0))
    x = w * Dv; Z = x.sum(0) / np.sqrt((x ** 2).sum(0))
    return stats.norm.sf(Z)

def gen(cfg, rng):
    N, n, K, active = cfg["N"], cfg["n"], cfg["K"], cfg["active"]
    D, Y = [], []
    t = np.arange(n)
    for i in range(N):
        sig = np.exp(rng.normal(0, 0.5)) if cfg.get("het") else 1.0
        Z = rng.standard_normal((n, K))
        if cfg.get("drift"): Z[:, 0] = (t - t.mean()) / t.std() + 0.3 * rng.standard_normal(n)
        b = np.zeros(K)
        for k in active: b[k] = rng.normal(0, np.sqrt(cfg["ratio"]))
        if cfg.get("ar"):
            e = np.empty(n); e[0] = rng.standard_normal()
            for s in range(1, n): e[s] = 0.5 * e[s - 1] + np.sqrt(0.75) * rng.standard_normal()
        elif cfg.get("t3"): e = rng.standard_t(3, n) / np.sqrt(3)
        else: e = rng.standard_normal(n)
        y = rng.normal(0, .5) + Z @ (0.3 + b) + sig * e
        D.append(np.column_stack([np.ones(n), Z])); Y.append(y)
    return D, Y

def fp(sel, active):
    s = set(np.where(sel)[0]); a = set(active)
    return len(s - a) / max(1, len(s)), (len(s & a) / len(a) if a else np.nan)

def job(args):
    name, cfg, rep = args
    rng = np.random.default_rng(zlib.crc32(f"{name}-{rep}".encode()))
    D, Y = gen(cfg, rng); K = cfg["K"]; out = {}
    out["SM (2 blocks)"] = fp(sel_fn(D, Y, K, q=Q, seed=rep, folds=2).selected, cfg["active"])
    out["SM (4 blocks)"] = fp(sel_fn(D, Y, K, q=Q, seed=rep, folds=4).selected, cfg["active"])
    out["Robust test"] = fp(bh(swamy_het(D, Y), Q), cfg["active"])
    out["Leave-out (full data)"] = fp(bh(lo_test(D, Y, K), Q), cfg["active"])
    return name, out

SCEN = {
    "A typical design, 2 varying (N=60, n=200, K=4)": dict(N=60, n=200, K=4, active=[0, 1], ratio=0.004),
    "B same, heteroscedastic": dict(N=60, n=200, K=4, active=[0, 1], ratio=0.004, het=True),
    "C global null, heteroscedastic": dict(N=60, n=200, K=4, active=[], het=True),
    "D global null, t3": dict(N=60, n=200, K=4, active=[], t3=True),
    "E global null, AR(1) + time-ordered covariate": dict(N=60, n=200, K=4, active=[], ar=True, drift=True),
}
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    res = {}
    with Pool(2) as p:
        for nm, out in p.imap_unordered(job, [(n, c, r) for n, c in SCEN.items() for r in range(reps)], chunksize=10):
            for m, v in out.items(): res.setdefault(nm, {}).setdefault(m, []).append(v)
    summ = {nm: {m: dict(fdr=round(float(np.mean([a for a, _ in v])), 3),
                         power=(None if np.isnan(v[0][1]) else round(float(np.mean([b for _, b in v])), 3)))
                 for m, v in d.items()} for nm, d in res.items()}
    for nm in sorted(summ): print(nm, summ[nm])
    json.dump(summ, open(str(_HERE / 'power_v3.json'), "w"), indent=1)
