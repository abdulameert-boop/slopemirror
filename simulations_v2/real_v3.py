"""ELP and BLP with slopemirror v0.3 defaults (blocked split, copy-2 precision weights):
full-data Z, common item split, stability over 21 rotated splits, and SlopeMirror selection rates in random
ELP subsamples of 30 and 60 participants (200 each)."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, str(_ROOT / 'package'))
from slopemirror import designs_from_dataframe, select_random_slopes

def prep(trials, items, subj, item, rt, acc, lex, order, covs):
    tr = pd.read_csv(trials, low_memory=False); it = pd.read_csv(items, low_memory=False)
    df = tr.merge(it, left_on=item, right_on="Word", how="left")
    df = df[(df[lex] == 1) & (df[acc] == 1) & (df[rt] >= 200) & (df[rt] <= 3000)].copy()
    df["y"] = np.log(df[rt])
    return designs_from_dataframe(df, subj, "y", covs, order=order, item=item)

SETS = {
    "ELP": (str(_ROOT / 'data' / 'elp' / 'trials_placebo.csv'), str(_ROOT / 'elp' / 'items_official.csv'), "subject_id", "item",
            "rt", "acc", "lex", "order",
            ["Log_Freq_HAL", "Length", "OrthoN_ELP", "BigramMean", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]),
    "BLP": (str(_ROOT / 'data' / 'blp' / 'blp_trials_prepped.csv'), str(_ROOT / 'data' / 'blp' / 'blp_items.csv'), "participant", "spelling",
            "rt", "accuracy", "lex", "order",
            ["LogFreq", "Length", "OrthoN", "LogBigram", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]),
}
out = {}
for name, args in SETS.items():
    D, Y, ids, H = prep(*args); covs = args[-1]; K = len(covs)
    r4 = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1)                       # default (4 blocks here)
    r = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1, n_splits=21)          # 2-block splits, stability
    ri = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1, halves=H)
    out[name] = dict(folds_default=r4.info["folds"],
                     full={c: dict(Z_default=round(float(r4.Z[k]), 2), sel_default=bool(r4.selected[k]),
                                   Z_2block=round(float(r.Z[k]), 2), Z_item=round(float(ri.Z[k]), 2),
                                   sel_item=bool(ri.selected[k]),
                                   stability=round(float(r.info["stability"][k]), 2)) for k, c in enumerate(covs)})
    print(name, len(D)); print(pd.DataFrame(out[name]["full"]).T.to_string(), flush=True)
    if name == "ELP":
        rng = np.random.default_rng(2026); sub = {}
        for N in (30, 60):
            sel = np.zeros(K)
            for rep in range(200):
                idx = rng.choice(len(D), N, replace=False)
                sel += select_random_slopes([D[i] for i in idx], [Y[i] for i in idx], K, q=0.1, seed=rep).selected
            sub[N] = dict(zip(covs, np.round(sel / 200, 3).tolist())); print(N, sub[N], flush=True)
        out[name]["subsamples_SM"] = sub
json.dump(out, open(str(_HERE / 'real_v3.json'), "w"), indent=1)
