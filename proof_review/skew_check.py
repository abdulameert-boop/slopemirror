"""Null behaviour of the self-normalised statistic with skewed (centred exponential / log-normal) trial errors."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, numpy as np
sys.path.insert(0, str(_ROOT / 'package'))
from slopemirror import cross_fitted_statistics
def run(dist, N, n=64, reps=2000, seed=3):
    rng = np.random.default_rng(seed); Z = []
    for _ in range(reps):
        D, Y = [], []
        for i in range(N):
            z = rng.standard_normal(n)
            if dist == "exp": e = rng.exponential(1, n) - 1
            else: g = rng.lognormal(0, 1, n); e = (g - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e)
            sig = np.exp(rng.normal(0, 0.5))
            D.append(np.column_stack([np.ones(n), z])); Y.append(0.5 * z + sig * e)
        Z.append(cross_fitted_statistics(D, Y, 1, "block", rng)["Z"][0])
    Z = np.array(Z); return dict(size=float(np.mean(Z > 1.645)), pos=float(np.mean(Z > 0)), mean=float(Z.mean()))
out = {f"{d} N={N}": run(d, N) for d in ("exp", "lognormal") for N in (20, 100)}
print(json.dumps(out, indent=1)); json.dump(out, open(str(_HERE / 'skew_check.json'), "w"), indent=1)
