"""Exogenous item covariates computed from the ELP word list itself (no external norms needed):
length, Coltheart's N (one-letter substitution neighbours among ELP words), mean log bigram type
frequency, capitalised (proper noun), vowel-group count (rough syllable proxy).
Also a design covariate: whether the previous stimulus was a nonword (stimulus sequence, not response).
Usage: python3 -I elp_covariates.py elp_trials.csv items.csv trials_prepped.csv"""
import sys, re
from collections import Counter
import numpy as np, pandas as pd

trials = pd.read_csv(sys.argv[1])
words = sorted({str(x) for x in trials.loc[trials.lex == 1, "item"].dropna()})
low = [w.lower() for w in words]

pat = Counter()
for w in set(low):
    for i in range(len(w)):
        pat[w[:i] + "*" + w[i + 1:]] += 1
def coltheart(w):
    return sum(pat[w[:i] + "*" + w[i + 1:]] - 1 for i in range(len(w)))

big = Counter(b for w in set(low) for b in zip(w, w[1:]))
def bigram(w):
    bs = list(zip(w, w[1:]))
    return np.mean([np.log(big[b]) for b in bs]) if bs else np.nan

items = pd.DataFrame({"Word": words})
items["Length"] = [len(w) for w in low]
items["OrthoN"] = [coltheart(w) for w in low]
items["BigramLogFreq"] = [bigram(w) for w in low]
items["Capitalised"] = [int(w[:1].isupper()) for w in words]
items["VowelGroups"] = [len(re.findall(r"[aeiouy]+", w)) for w in low]
items.to_csv(sys.argv[2], index=False)

trials = trials.sort_values(["subject_id", "order"])
trials["PrevNonword"] = (trials.groupby("subject_id")["lex"].shift(1) == 0).astype(float)
trials.loc[trials.groupby("subject_id").cumcount() == 0, "PrevNonword"] = np.nan
trials.to_csv(sys.argv[3], index=False)
print(items.describe().round(2).T)
print("corr:\n", items.drop(columns="Word").corr().round(2))
