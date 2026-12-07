import numpy as np, pandas as pd
from slopemirror import select_random_slopes, designs_from_dataframe

def test_dataframe_roundtrip():
    rng = np.random.default_rng(3)
    rows = []
    for s in range(120):
        b = rng.normal(0, 0.4)                       # slope of x1 varies, x2 does not
        for t in range(80):
            x1, x2 = rng.normal(), rng.normal()
            rows.append((s, t, x1, x2, 1 + (0.5 + b) * x1 + 0.3 * x2 + rng.normal()))
    df = pd.DataFrame(rows, columns=["subj", "trial", "x1", "x2", "y"])
    D, Y, ids = designs_from_dataframe(df, "subj", "y", ["x1", "x2"], order="trial")
    assert len(D) == 120 and D[0].shape == (80, 3)
    res = select_random_slopes(D, Y, K=2, names=["x1", "x2"], q=0.1, seed=1)
    assert res.selected[0]

def test_multisplit_and_item_halves():
    rng = np.random.default_rng(5); rows = []
    items = np.arange(100); zi = rng.normal(size=100); ui = rng.normal(0, 0.7, 100)
    for s in range(80):
        b = rng.normal(0, 0.4)
        for t, j in enumerate(rng.permutation(items)):
            rows.append((s, t, j, zi[j], 1 + ui[j] + (0.5 + b) * zi[j] + rng.normal()))
    df = pd.DataFrame(rows, columns=["subj", "trial", "item", "z", "y"])
    D, Y, ids, H = designs_from_dataframe(df, "subj", "y", ["z"], order="trial", item="item")
    r1 = select_random_slopes(D, Y, K=1, q=0.1, seed=1, halves=H)
    r2 = select_random_slopes(D, Y, K=1, q=0.1, seed=1, n_splits=11)
    assert r1.selected[0] and r2.selected[0]
