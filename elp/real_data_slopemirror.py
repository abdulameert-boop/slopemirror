"""SlopeMirror on real trial-level data (e.g. English Lexicon Project / British Lexicon Project).

Usage (ELP):
  1. Build elp.csv with the R script trial-level-ldt.R from https://github.com/JackEdTaylor/read-elp
     (trial-level data from https://osf.io/eu5ca/).
  2. Download the ELP item table (word properties) from https://elexicon.wustl.edu as items.csv.
  3. python3 real_data_slopemirror.py --trials elp.csv --items items.csv \
        --subject Subject_ID --item Item --item-key Word --rt LDT_RT --acc Accuracy \
        --lex Lexicality --order Trial_Order \
        --covariates LgSUBTLWF Length OLD BG_Mean NSyll NMorph --add-order \
        --splits 50 --q 0.1 --out results
  Column names of the item table vary by download; pass the names your file uses.

Generic use: any long-format table with a cluster id, a response and within-cluster covariates
  python3 real_data_slopemirror.py --trials data.csv --subject id --y outcome --covariates x1 x2 x3
"""
import argparse, json, sys
import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------ core (same maths as slopemirror.py)
def ols(D, y):
    G = np.linalg.inv(D.T @ D)
    th = G @ D.T @ y
    r = y - D @ th
    return th, np.diag(G), r @ r, len(y) - D.shape[1]

def slopemirror(groups, K, rng, split="interleave"):
    """groups: list of (D_i, y_i) with D_i = [1, z_1..z_K, nuisance...] ordered in time.
    Returns dict of per-slope statistics."""
    N = len(groups)
    th1 = np.empty((N, K)); th2 = np.empty((N, K)); a1 = np.empty((N, K)); a2 = np.empty((N, K))
    rss = 0.0; df = 0
    for i, (D, y) in enumerate(groups):
        n = len(y); idx = np.arange(n)
        if split == "interleave":
            off = rng.integers(2); i1, i2 = idx[off::2], idx[1 - off::2]
        elif split == "block":
            i1, i2 = idx[: n // 2], idx[n // 2:]
        else:                                                   # random
            p = rng.permutation(n); i1, i2 = np.sort(p[: n // 2]), np.sort(p[n // 2:])
        t, g, r, f = ols(D[i1], y[i1]); th1[i], a1[i] = t[1:K + 1], g[1:K + 1]; rss += r; df += f
        t, g, r, f = ols(D[i2], y[i2]); th2[i], a2[i] = t[1:K + 1], g[1:K + 1]; rss += r; df += f
    s2 = rss / df
    w = 1 / (a1 * a2); w = w / w.sum(0)
    p1 = (1 / a1) / (1 / a1).sum(0)
    u1 = th1 - (p1 * th1).sum(0); u2 = th2 - (w * th2).sum(0)
    x = w * u1 * u2
    T = x.sum(0)
    Z = T / np.sqrt((x ** 2).sum(0))
    p_sn = stats.norm.sf(Z)
    # Gaussian conditional p-value (needs homoscedastic errors)
    p_g = np.empty(K)
    for k in range(K):
        C = np.eye(N) - np.outer(np.ones(N), p1[:, k])
        Om = C @ np.diag(s2 * a1[:, k]) @ C.T
        aa = w[:, k] * u2[:, k]
        p_g[k] = stats.norm.sf(T[k] / np.sqrt(aa @ Om @ aa))
    c = (w * (1 - p1 - w + (p1 * w).sum(0))).sum(0)                 # Prop. A.4 constant
    var_hat = T / c                                                  # unbiased for sigma_k^2 (response units)
    W = T / np.sqrt((w ** 2 * a1 * a2).sum(0))
    return dict(Z=Z, p_sn=p_sn, p_gauss=p_g, W=W, var_hat=var_hat, sigma2_eps=s2)

def bh(p, q):
    m = len(p); o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, m + 1) / m)[0]
    sel = np.zeros(m, bool)
    if len(ok): sel[o[: ok.max() + 1]] = True
    return sel

def by(p, q):
    return bh(p, q / np.sum(1 / np.arange(1, len(p) + 1)))

def knockoff_plus(W, q):
    for t in np.sort(np.abs(W[W != 0])):
        if (1 + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return W >= t
    return np.zeros(len(W), bool)

def swamy(groups, K):
    fits = [ols(D, y) for D, y in groups]
    s2 = sum(f[2] for f in fits) / sum(f[3] for f in fits)
    th = np.array([f[0][1:K + 1] for f in fits]); a = np.array([f[1][1:K + 1] for f in fits])
    wt = 1 / a; bar = (wt * th).sum(0) / wt.sum(0)
    return stats.chi2.sf(((th - bar) ** 2 / (s2 * a)).sum(0), len(groups) - 1)

# ------------------------------------------------------------------ data preparation
def prepare(args):
    df = pd.read_csv(args.trials, low_memory=False)
    if args.items:
        it = pd.read_csv(args.items, low_memory=False)
        df = df.merge(it, left_on=args.item, right_on=args.item_key, how="left")
    if args.rt:                                                       # reaction-time study
        if args.lex: df = df[df[args.lex] == 1]
        if args.acc: df = df[df[args.acc] == 1]
        df = df[(df[args.rt] >= args.rt_min) & (df[args.rt] <= args.rt_max)]
        r = df[args.rt].astype(float)
        df["_y"] = {"inverse": -1000.0 / r, "log": np.log(r), "none": r}[args.transform]
    else:
        df["_y"] = df[args.y]
    df = df.sort_values([args.subject, args.order] if args.order else [args.subject])
    covs = list(args.covariates)
    if args.add_order and args.order:
        df["_order"] = df.groupby(args.subject)[args.order].rank() / 1000.0; covs.append("_order")
    # NOTE: never use a lagged response (previous RT) as a covariate: with a within-cluster split the
    # regressor of one copy then carries errors of the other copy and the null symmetry fails.
    df = df.dropna(subset=covs + ["_y"])
    for c in covs:                                                    # global standardisation
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    groups, ids = [], []
    d = 1 + len(covs)
    for sid, g in df.groupby(args.subject, sort=False):
        if len(g) < max(2 * d + 2, args.min_n):
            continue
        D = np.column_stack([np.ones(len(g)), g[covs].to_numpy(float)])
        groups.append((D, g["_y"].to_numpy(float))); ids.append(sid)
    return groups, covs, ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True); ap.add_argument("--items")
    ap.add_argument("--subject", required=True); ap.add_argument("--item"); ap.add_argument("--item-key")
    ap.add_argument("--rt"); ap.add_argument("--y"); ap.add_argument("--acc"); ap.add_argument("--lex")
    ap.add_argument("--order"); ap.add_argument("--covariates", nargs="+", required=True)
    ap.add_argument("--add-order", action="store_true")
    ap.add_argument("--transform", default="inverse", choices=["inverse", "log", "none"])
    ap.add_argument("--rt-min", type=float, default=200); ap.add_argument("--rt-max", type=float, default=3000)
    ap.add_argument("--min-n", type=int, default=40)
    ap.add_argument("--splits", type=int, default=50); ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--split", default="interleave", choices=["interleave", "block", "random"])
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--out", default="results")
    args = ap.parse_args()

    groups, covs, ids = prepare(args)
    K = len(covs); rng = np.random.default_rng(args.seed)
    print(f"clusters N = {len(groups)}, median n_i = {int(np.median([len(y) for _, y in groups]))}, K = {K}")

    main_res = slopemirror(groups, K, rng, args.split)
    # stability over repeated splits: how often each slope is selected (SN + BH)
    freq = np.zeros(K); zs = []
    for _ in range(args.splits):
        r = slopemirror(groups, K, rng, "random" if args.split == "random" else args.split)
        freq += bh(r["p_sn"], args.q); zs.append(r["Z"])
    table = pd.DataFrame({
        "slope": covs,
        "Z_selfnorm": main_res["Z"], "p_selfnorm": main_res["p_sn"],
        "selected_BH": bh(main_res["p_sn"], args.q), "selected_BY": by(main_res["p_sn"], args.q),
        "p_gauss": main_res["p_gauss"], "selected_knockoff+": knockoff_plus(main_res["W"], args.q),
        "p_swamy": swamy(groups, K), "selected_swamy_BH": bh(swamy(groups, K), args.q),
        "slope_variance_hat": main_res["var_hat"],
        "selection_freq_over_splits": freq / args.splits,
        "median_Z_over_splits": np.median(np.array(zs), 0),
    })
    table.to_csv(args.out + "_slopes.csv", index=False)
    with open(args.out + "_meta.json", "w") as f:
        json.dump(dict(N=len(groups), K=K, covariates=covs, q=args.q, split=args.split,
                       sigma2_eps=float(main_res["sigma2_eps"])), f, indent=1)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
