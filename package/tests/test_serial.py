import numpy as np
from slopemirror import cross_fitted_statistics

def test_block_split_robust_to_ar1_with_drifting_covariate():
    rng = np.random.default_rng(7); n, N = 128, 100; t = np.arange(n); zs = []
    for _ in range(60):
        D, Y = [], []
        for i in range(N):
            z = (t - t.mean()) / t.std() + 0.3 * rng.standard_normal(n)
            e = np.empty(n); e[0] = rng.standard_normal()
            for s in range(1, n): e[s] = 0.5 * e[s - 1] + np.sqrt(0.75) * rng.standard_normal()
            D.append(np.column_stack([np.ones(n), z])); Y.append(1 + 0.5 * z + e)
        zs.append(cross_fitted_statistics(D, Y, 1, "block", rng)["Z"][0])
    zs = np.array(zs)
    assert abs(zs.mean()) < 0.5 and np.mean(zs > 1.645) < 0.15
