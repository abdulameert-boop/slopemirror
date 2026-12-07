"""Null size of the self-normalised SlopeMirror test (one-sided 5%) under AR(1) trial errors,
for covariates with different temporal structure. No slope varies; errors AR(1) with phi.
Covariates: iid (randomised item order), drift (smooth trend over the session, e.g. trial order),
blocks (condition alternating in blocks of 16 trials)."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, numpy as np
sys.path.insert(0, str(_ROOT / 'package'))
from slopemirror import cross_fitted_statistics

def run(kind, phi, split, N=100, n=128, reps=1000, seed=1):
    rng = np.random.default_rng(seed); rej = 0
    t = np.arange(n)
    for _ in range(reps):
        D, Y = [], []
        for i in range(N):
            if kind == "iid": z = rng.standard_normal(n)
            elif kind == "drift": z = (t - t.mean()) / t.std() + 0.3 * rng.standard_normal(n)
            else: z = np.where((t // 16) % 2 == 0, 1.0, -1.0)
            e = np.empty(n); e[0] = rng.standard_normal()
            for s in range(1, n): e[s] = phi * e[s - 1] + np.sqrt(1 - phi**2) * rng.standard_normal()
            sig = np.exp(rng.normal(0, 0.5))
            D.append(np.column_stack([np.ones(n), z])); Y.append(1 + 0.5 * z + sig * e)
        r = cross_fitted_statistics(D, Y, 1, split, rng)
        rej += r["Z"][0] > 1.645
    return rej / reps

out = {}
for kind in ("iid", "drift", "blocks"):
    for phi in (0.0, 0.5):
        for split in ("interleave", "block"):
            out[f"{kind} phi={phi} {split}"] = v = run(kind, phi, split)
            print(kind, phi, split, v, flush=True)
json.dump(out, open(str(_HERE / 'ar1_covariate_check.json'), "w"), indent=1)
