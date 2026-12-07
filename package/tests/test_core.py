import numpy as np
from slopemirror import select_random_slopes, cross_fitted_statistics, benjamini_hochberg, knockoff_plus
from slopemirror.simulate import simulate

def test_null_symmetry():
    # under the global null the sign of Z is a fair coin
    pos = []
    for s in range(200):
        D, y = simulate(N=60, n=40, K=4, active=(), seed=s)
        st = cross_fitted_statistics(D, y, 4, "random", np.random.default_rng(s))
        pos.extend((st["Z"] > 0).tolist())
    assert abs(np.mean(pos) - 0.5) < 0.04

def test_detects_active_and_controls_errors():
    hits, false = [], []
    for s in range(30):
        D, y = simulate(N=120, n=64, K=6, active=(0, 1), slope_var=0.05, het=True, seed=100 + s)
        r = select_random_slopes(D, y, 6, q=0.1, seed=s)
        hits.append(r.selected[:2].mean()); false.append(r.selected[2:].any())
    assert np.mean(hits) > 0.9
    assert np.mean(false) < 0.25

def test_variance_estimate_unbiased():
    est = []
    for s in range(60):
        D, y = simulate(N=200, n=64, K=2, active=(0,), slope_var=0.1, seed=500 + s)
        est.append(cross_fitted_statistics(D, y, 2, "random", np.random.default_rng(s))["variance"][0])
    assert abs(np.mean(est) - 0.1) < 0.015

def test_procedures():
    assert benjamini_hochberg(np.array([0.001, 0.02, 0.5]), 0.05).tolist() == [True, True, False]
    assert not knockoff_plus(np.array([3.0, 2.0, -1.0]), 0.1).any()   # needs >= 1/q selections

def test_four_blocks_null_and_power():
    from slopemirror import select_random_slopes
    from slopemirror.simulate import simulate
    hits, false = [], []
    for s in range(20):
        D, y = simulate(N=80, n=200, K=4, active=(0,), slope_var=0.05, het=True, seed=300 + s)
        r = select_random_slopes(D, y, 4, q=0.1, seed=s, folds=4)
        assert r.info["folds"] == 4
        hits.append(r.selected[0]); false.append(r.selected[1:].any())
    assert np.mean(hits) > 0.8 and np.mean(false) < 0.3
