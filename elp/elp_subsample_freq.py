"""ELP small-N analyses with the official ELP item covariates (incl. HAL log frequency); part (A) only.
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
a.trials, a.items, a.subject, a.item, a.item_key = "trials_placebo.csv", "items_official.csv", "subject_id", "item", "Word"
a.rt, a.acc, a.lex, a.order, a.transform, a.y = "rt", "acc", "lex", "order", "log", None
a.covariates = ["Log_Freq_HAL", "Length", "OrthoN_ELP", "BigramMean", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]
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

json.dump(dict(A=resA, covariates=covs), open(str(_HERE / 'elp_subsample_freq.json'), "w"), indent=1)
