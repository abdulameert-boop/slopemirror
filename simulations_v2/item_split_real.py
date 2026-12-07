"""Robustness to crossed item effects in ELP and BLP: blocked split versus a common item split
(each word assigned to half 1 or 2 by a stable hash, identically for all participants)."""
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

out = {}
for name, args in {
    "ELP": (str(_ROOT / 'data' / 'elp' / 'trials_placebo.csv'), str(_ROOT / 'elp' / 'items_official.csv'), "subject_id", "item",
            "rt", "acc", "lex", "order",
            ["Log_Freq_HAL", "Length", "OrthoN_ELP", "BigramMean", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]),
    "BLP": (str(_ROOT / 'data' / 'blp' / 'blp_trials_prepped.csv'), str(_ROOT / 'data' / 'blp' / 'blp_items.csv'), "participant", "spelling",
            "rt", "accuracy", "lex", "order",
            ["LogFreq", "Length", "OrthoN", "LogBigram", "Syllables", "PrevNonword", "PlaceboItem", "PlaceboTrial"]),
}.items():
    D, Y, ids, H = prep(*args)
    covs = args[-1]; K = len(covs)
    rb = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1)
    ri = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1, halves=H)
    rm = select_random_slopes(D, Y, K, names=covs, q=0.1, seed=1, n_splits=21)
    out[name] = {c: dict(Z_block=round(float(rb.Z[k]), 2), Z_item=round(float(ri.Z[k]), 2), Z_multi=round(float(rm.Z[k]), 2),
                         sel_block=bool(rb.selected[k]), sel_item=bool(ri.selected[k]), sel_multi=bool(rm.selected[k]))
                 for k, c in enumerate(covs)}
    print(name, len(D)); print(pd.DataFrame(out[name]).T.to_string(), flush=True)
json.dump(out, open(str(_HERE / 'item_split_real.json'), "w"), indent=1)
