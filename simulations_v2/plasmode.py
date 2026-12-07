"""Plasmode study on the ELP: null data with REAL trial-level noise.
For each participant, y* = a_i + Z_i beta_bar + r_i', where r_i' is the OLS residual sequence of ANOTHER, randomly
paired participant, in its real trial order (cycled to length n_i). It keeps real skew, heteroscedasticity and
serial correlation but is not orthogonal to participant i's design (a participant's own residuals would be, which
makes every full-data slope identical and the null degenerate). beta_bar is the average slope, so no slope varies. Alternative: add slope deviations of the ELP sizes to frequency, neighbourhood size and
previous nonword. Subsamples of N participants; methods: SlopeMirror (defaults; 4 blocks here), SlopeMirror with
2 blocks, the robust slope-homogeneity test, and the LRT with participant-specific variances."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, importlib.util
import numpy as np, pandas as pd
from multiprocessing import Pool
_spec = importlib.util.spec_from_file_location("smpkg", str(_ROOT / 'package' / 'slopemirror' / '__init__.py'),
                                               submodule_search_locations=[str(_ROOT / 'package' / 'slopemirror')])
smpkg = importlib.util.module_from_spec(_spec); sys.modules["smpkg"] = smpkg; _spec.loader.exec_module(smpkg)
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
from fair_swamy import swamy_het
from sim_v2 import lrt_het
from lrt_full import lrt_full
Q = 0.10
COVS = ["Log_Freq_HAL", "Length", "OrthoN_ELP", "BigramMean", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]

def load():
    tr = pd.read_csv(str(_ROOT / 'data' / 'elp' / 'trials_placebo.csv'), low_memory=False)
    it = pd.read_csv(str(_ROOT / 'elp' / 'items_official.csv'), low_memory=False)
    df = tr.merge(it, left_on="item", right_on="Word", how="left")
    df = df[(df.lex == 1) & (df.acc == 1) & (df.rt >= 200) & (df.rt <= 3000)].copy(); df["y"] = np.log(df.rt)
    D, Y, ids = smpkg.designs_from_dataframe(df, "subject_id", "y", COVS, order="order")
    B = np.array([np.linalg.lstsq(X, y, rcond=None)[0] for X, y in zip(D, Y)])
    bbar = B[:, 1:].mean(0)
    R = [y - X @ B[i] for i, (X, y) in enumerate(zip(D, Y))]
    return D, B, bbar, R

D, B, bbar, R = load()

def null_response(i, rng):
    """Null response for recipient i: its own intercept, the average slopes, and the real residual sequence of a
    randomly drawn different participant (re-drawn in every replicate), in its real trial order, cycled to n_i."""
    j = int(rng.integers(len(D) - 1)); j += j >= i
    return D[i][:, 0] * B[i, 0] + D[i][:, 1:] @ bbar + np.resize(R[j], len(D[i]))

ACT = {0: 0.021, 2: 0.009, 5: 0.015}

def job(a):
    N, alt, r = a
    rng = np.random.default_rng(10007 * N + 31 * r + alt)
    idx = rng.choice(len(D), N, replace=False)
    Ds = [D[i] for i in idx]; Ys = []
    for i in idx:
        y = null_response(i, rng)
        if alt:
            for k, sd in ACT.items(): y = y + D[i][:, 1 + k] * rng.normal(0, sd)
        Ys.append(y)
    K = len(COVS); act = set(ACT) if alt else set()
    out = {}
    sels = {"SlopeMirror (default)": smpkg.select_random_slopes(Ds, Ys, K, q=Q, seed=r).selected,
            "SlopeMirror (2 blocks)": smpkg.select_random_slopes(Ds, Ys, K, q=Q, seed=r, folds=2).selected,
            "Robust test": smpkg.benjamini_hochberg(swamy_het(Ds, Ys), Q)}
    if r < 100:
        sels["LRT, participant-specific variances (plug-in)"] = smpkg.benjamini_hochberg(lrt_het(Ds, Ys, K), Q)
        sels["LRT, participant-specific variances (full ML)"] = smpkg.benjamini_hochberg(lrt_full(Ds, Ys, K), Q)
    for m, sel in sels.items():
        s = set(np.where(sel)[0])
        out[m] = (len(s - act) / max(1, len(s)), (len(s & act) / len(act)) if act else np.nan)
    return (N, alt), out

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    res = {}
    with Pool(2) as p:
        for key, out in p.imap_unordered(job, [(N, alt, r) for N in (30, 60, 120) for alt in (0, 1) for r in range(reps)], chunksize=5):
            for m, v in out.items(): res.setdefault(key, {}).setdefault(m, []).append(v)
    summ = {}
    for (N, alt), d in sorted(res.items()):
        k = f"N={N}, {'3 varying slopes' if alt else 'no slope varies'}"
        summ[k] = {m: dict(fdr=round(float(np.mean([a for a, _ in v])), 3),
                           power=(None if not alt else round(float(np.mean([b for _, b in v])), 3)), reps=len(v))
                   for m, v in d.items()}
        print(k, summ[k], flush=True)
    json.dump(summ, open(str(_HERE / 'plasmode.json'), "w"), indent=1)
