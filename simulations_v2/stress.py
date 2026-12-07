"""Stress tests: global-null false-positive rate (FDR = FWER) of SlopeMirror (package defaults) and of the
robust slope-homogeneity test under adversarial conditions, plus power under non-normal random slopes."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, zlib, importlib.util
import numpy as np
from multiprocessing import Pool
_spec = importlib.util.spec_from_file_location("smpkg", str(_ROOT / 'package' / 'slopemirror' / '__init__.py'),
                                               submodule_search_locations=[str(_ROOT / 'package' / 'slopemirror')])
smpkg = importlib.util.module_from_spec(_spec); sys.modules["smpkg"] = smpkg; _spec.loader.exec_module(smpkg)
sel_fn, bh, by = smpkg.select_random_slopes, smpkg.benjamini_hochberg, smpkg.benjamini_yekutieli
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
from fair_swamy import swamy_het
Q = 0.10

def gen(c, rng):
    N, K = c.get("N", 60), c.get("K", 4); D, Y = [], []
    for i in range(N):
        n = int(rng.integers(*c["nrange"])) if "nrange" in c else c.get("n", 200)
        t = np.arange(n)
        sig = np.exp(rng.normal(0, 0.5))
        if c.get("corr"):                                  # covariates correlated 0.8 within participants
            L = np.linalg.cholesky(0.8 * np.ones((K, K)) + 0.2 * np.eye(K)); Z = rng.standard_normal((n, K)) @ L.T
        else:
            Z = rng.standard_normal((n, K))
        if c.get("design_sigma"):                          # noisier participants also have shifted covariates
            Z = Z + 0.5 * np.log(sig)
        if c.get("time_cov"): Z[:, 0] = (t - t.mean()) / t.std()
        e = rng.standard_normal(n)
        if c.get("exgauss"): e = rng.normal(0, 0.5, n) + rng.exponential(1.0, n) - 1.0
        if c.get("fatigue"): e = e * np.sqrt(np.linspace(0.5, 2.0, n))
        if c.get("outliers"): e = e + (rng.random(n) < 0.02) * rng.normal(0, 6, n)
        b = np.zeros(K)
        for k in c.get("active", []):
            b[k] = (rng.choice([-1, 1]) * 0.08 if c.get("bimodal") else rng.normal(0, 0.08))
        y = rng.normal(0, c.get("int_sd", 0.5)) + Z @ (0.3 + b) + sig * e
        X = np.column_stack([np.ones(n), Z])
        if c.get("missing"):
            keep = rng.random(n) > 0.2; X, y = X[keep], y[keep]
        D.append(X); Y.append(y)
    return D, Y

def job(a):
    nm, c, r = a
    rng = np.random.default_rng(zlib.crc32(f"{nm}-{r}".encode()))
    D, Y = gen(c, rng); K = D[0].shape[1] - 1; act = set(c.get("active", []))
    mode = "selfnorm-by" if c.get("corr") else "selfnorm"
    res = sel_fn(D, Y, K, q=Q, seed=r, mode=mode)
    p = swamy_het(D, Y); s2 = (by if c.get("corr") else bh)(p, Q)
    out = {}
    for m, sel in (("SlopeMirror", res.selected), ("Robust test", s2)):
        s = set(np.where(sel)[0])
        out[m] = (len(s - act) / max(1, len(s)), (len(s & act) / len(act)) if act else np.nan)
    return nm, out, res.info.get("folds")

SCEN = {
    "Unbalanced trials (60-400 per participant)": dict(nrange=(60, 400)),
    "Outliers (2% of trials, SD 6)": dict(outliers=True),
    "Ex-Gaussian (skewed) errors": dict(exgauss=True),
    "Covariates correlated .8 (BY)": dict(corr=True),
    "Small sample (N = 15)": dict(N=15),
    "Few trials (n = 40, K = 3)": dict(n=40, K=3),
    "Many candidates (K = 20, n = 300)": dict(K=20, n=300),
    "Fatigue: error variance grows over session + time covariate": dict(fatigue=True, time_cov=True),
    "Error SD related to covariate levels": dict(design_sigma=True),
    "Large random-intercept variance (SD 3)": dict(int_sd=3.0),
    "20% of trials missing at random": dict(missing=True),
    "Bimodal random slopes, 2 varying (power)": dict(active=[0, 1], bimodal=True),
}
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    res, folds = {}, {}
    with Pool(2) as p:
        for nm, out, f in p.imap_unordered(job, [(n, c, r) for n, c in SCEN.items() for r in range(reps)], chunksize=10):
            folds.setdefault(nm, set()).add(f)
            for m, v in out.items(): res.setdefault(nm, {}).setdefault(m, []).append(v)
    summ = {}
    for nm in SCEN:
        summ[nm] = {m: dict(fdr=round(float(np.mean([a for a, _ in v])), 3),
                            power=(None if np.isnan(v[0][1]) else round(float(np.mean([b for _, b in v])), 3)))
                    for m, v in res[nm].items()}
        summ[nm]["folds"] = sorted(folds[nm])
        print(nm, summ[nm], flush=True)
    json.dump(summ, open(str(_HERE / 'stress.json'), "w"), indent=1)
