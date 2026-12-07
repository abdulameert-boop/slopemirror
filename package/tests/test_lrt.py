import numpy as np
from slopemirror import lrt_select


def test_lrt_select_finds_varying_slope():
    rng = np.random.default_rng(0)
    D, Y = [], []
    for i in range(60):
        Z = rng.standard_normal((80, 3)); X = np.column_stack([np.ones(80), Z])
        b = np.array([0.3 + rng.normal(0, 0.3), 0.3, 0.3])
        D.append(X); Y.append(Z @ b + rng.standard_normal(80))
    sel, p = lrt_select(D, Y, 3, q=0.1)
    assert sel[0] and p.shape == (3,)
