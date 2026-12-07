"""Prepare British Lexicon Project (Keuleers et al. 2012) data for SlopeMirror.
Inputs (from osf.io/b5sdk, CC BY-NC-SA 4.0): blp-trials.txt, blp-stimuli.txt (tab separated).
Outputs: blp_trials_prepped.csv, blp_items.csv (same layout as the ELP analysis)."""
import sys, numpy as np, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "."
tr = pd.read_csv(f"{src}/blp-trials.txt", sep="\t", low_memory=False, na_values=["NA"])
st = pd.read_csv(f"{src}/blp-stimuli.txt", sep="\t", low_memory=False, na_values=["NA"], keep_default_na=False)
tr = tr.sort_values(["participant", "order"])
tr["lex"] = (tr["lexicality"] == "W").astype(int)
# design-only covariate: was the previous stimulus a nonword? (never the previous RT: strict exogeneity)
tr["PrevNonword"] = tr.groupby("participant")["lex"].shift(1).map({0: 1.0, 1: 0.0})
rng = np.random.default_rng(20261206)
tr["PlaceboTrial"] = rng.standard_normal(len(tr))
items = pd.DataFrame({
    "Word": st["spelling"],
    "LogFreq": np.log10(pd.to_numeric(st["subtlex.frequency"], errors="coerce") + 1),
    "Length": pd.to_numeric(st["nletters"], errors="coerce"),
    "OrthoN": pd.to_numeric(st["coltheart.N"], errors="coerce"),
    "LogBigram": np.log10(pd.to_numeric(st["summed.bigram"], errors="coerce") + 1),
    "Syllables": pd.to_numeric(st["nsyl"], errors="coerce"),
})
items["PlaceboItem"] = rng.standard_normal(len(items))
items = items.drop_duplicates("Word")
tr[["participant", "order", "block", "spelling", "lex", "accuracy", "rt", "PrevNonword", "PlaceboTrial"]].to_csv(
    "blp_trials_prepped.csv", index=False)
items.to_csv("blp_items.csv", index=False)
w = tr[tr.lex == 1]
print("participants", tr.participant.nunique(), "trials", len(tr), "word trials", len(w),
      "matched", w.spelling.isin(set(items.Word)).mean().round(4))
print(w.groupby("participant").size().describe().round(0).to_dict())
print(items.drop(columns="Word").describe().loc[["count", "mean"]].round(2))
