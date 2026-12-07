"""ELP small-N analyses.
(A) Real-data subsamples: draw N participants, run SlopeMirror (self-normalised), robust Swamy and LRT;
    report selection rates for the six word covariates and the two placebo covariates.
(B) Semi-synthetic: keep the REAL designs D_i and each participant's REAL residual variance,
    simulate responses with three known random slopes, and measure FDR and power.
Run from the folder holding trials_placebo.csv and items_placebo.csv."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, time
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
import numpy as np
from scipy import stats
import real_data_slopemirror as R
from fair_swamy import swamy_het
from lrt import lrt_pvalues

class A: pass
a = A()
a.trials, a.items, a.subject, a.item, a.item_key = "trials_placebo.csv", "items_placebo.csv", "subject_id", "item", "Word"
a.rt, a.acc, a.lex, a.order, a.transform, a.y = "rt", "acc", "lex", "order", "log", None
a.covariates = ["Length", "OrthoN", "BigramLogFreq", "Capitalised", "VowelGroups", "PrevNonword", "PlaceboItem", "PlaceboTrial"]
a.add_order, a.rt_min, a.rt_max, a.min_n = False, 200, 3000, 40
groups, covs, ids = R.prepare(a); K = len(covs); Nall = len(groups)
print("N =", Nall, "K =", K, covs, flush=True)
q = 0.1; rng = np.random.default_rng(2026)

def run_methods(sub, do_lrt):
    D = [g[0] for g in sub]; Y = [g[1] for g in sub]
    r = R.slopemirror(sub, K, rng, "random")
    out = {"SlopeMirror": R.bh(r["p_sn"], q), "Swamy-robust": R.bh(swamy_het(D, Y), q)}
    if do_lrt:
        p, _ = lrt_pvalues(D, Y); out["LRT"] = R.bh(p, q)
    return out

# ---------- (A) real subsamples
resA = {}
for N, reps, nl in ((30, 200, 20), (60, 200, 20)):
    sel = {m: np.zeros(K) for m in ("SlopeMirror", "Swamy-robust", "LRT")}; cnt = {m: 0 for m in sel}
    for r_ in range(reps):
        idx = rng.choice(Nall, N, replace=False)
        o = run_methods([groups[i] for i in idx], r_ < nl)
        for m, s in o.items():
            sel[m] += s; cnt[m] += 1
    resA[N] = {m: dict(zip(covs, (sel[m] / cnt[m]).round(3).tolist())) for m in sel}
    print("A", N, json.dumps(resA[N]), flush=True)

# ---------- (B) semi-synthetic on real designs and real heteroscedasticity
fits = [R.ols(D, y) for D, y in groups]
sig = np.sqrt([f[2] / f[3] for f in fits])
beta = np.mean([f[0] for f in fits], 0)
active = [covs.index("Length"), covs.index("OrthoN"), covs.index("PrevNonword")]
resB = {}
for N, reps in ((30, 300), (60, 300), (120, 200)):
    for mult in (1.0, 0.25):                                   # real-size and 4x smaller slope variances
        fd = {m: [] for m in ("SlopeMirror", "Swamy-robust", "LRT")}; pw = {m: [] for m in fd}
        for r_ in range(reps):
            idx = rng.choice(Nall, N, replace=False); sub = []
            for i in idx:
                D = groups[i][0]; b = np.zeros(K + 1)
                b[0] = rng.normal(0, 0.15)
                for k in active:
                    b[1 + k] = rng.normal(0, np.sqrt(mult) * [0.027, 0.009, 0.014][active.index(k)])
                sub.append((D, D @ (beta + b) + sig[i] * rng.standard_normal(len(D))))
            o = run_methods(sub, r_ < 25)
            for m, s in o.items():
                chosen = set(np.where(s)[0]); act = set(active)
                fd[m].append(len(chosen - act) / max(1, len(chosen))); pw[m].append(len(chosen & act) / 3)
        resB[f"N={N}, var x{mult}"] = {m: dict(fdr=round(float(np.mean(fd[m])), 3), power=round(float(np.mean(pw[m])), 3),
                                              reps=len(fd[m])) for m in fd}
        print("B", N, mult, json.dumps(resB[f"N={N}, var x{mult}"]), flush=True)

json.dump(dict(A=resA, B=resB, covariates=covs), open(str(_HERE / 'elp_subsample.json'), "w"), indent=1)
