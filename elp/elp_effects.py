"""Effect sizes and LRT on ELP (log RT). Usage: python3 -I elp_effects.py"""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys, time, argparse
sys.argv = [sys.argv[0], "--trials", "trials_prepped.csv", "--items", "items.csv", "--subject", "subject_id",
            "--item", "item", "--item-key", "Word", "--rt", "rt", "--acc", "acc", "--lex", "lex", "--order", "order",
            "--covariates", "Length", "OrthoN", "BigramLogFreq", "Capitalised", "VowelGroups", "PrevNonword",
            "--transform", "log"]
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
import numpy as np, pandas as pd
import real_data_slopemirror as R
from lrt import lrt_pvalues
ap = argparse.ArgumentParser()
for a in ["--trials","--items","--subject","--item","--item-key","--rt","--acc","--lex","--order","--transform"]: ap.add_argument(a)
ap.add_argument("--covariates", nargs="+"); ap.add_argument("--y"); ap.add_argument("--add-order", action="store_true")
ap.add_argument("--rt-min", type=float, default=200); ap.add_argument("--rt-max", type=float, default=3000); ap.add_argument("--min-n", type=int, default=40)
args = ap.parse_args(sys.argv[1:])
groups, covs, ids = R.prepare(args); K = len(covs)
rng = np.random.default_rng(1)
res = R.slopemirror(groups, K, rng, "random")
fits = [R.ols(D, y) for D, y in groups]
th = np.array([f[0][1:K + 1] for f in fits])
mean_slope = th.mean(0)
sd = np.sqrt(np.clip(res["var_hat"], 0, None))
t0 = time.time(); D = [g[0] for g in groups]; Y = [g[1] for g in groups]
p_lrt, bnd = lrt_pvalues(D, Y); t_lrt = time.time() - t0
out = pd.DataFrame({"slope": covs, "mean_slope_log_ms_per_SD": mean_slope, "slope_SD_across_subjects": sd,
                    "SD_over_abs_mean": sd / np.abs(mean_slope), "Z_slopemirror": res["Z"], "p_LRT": p_lrt})
out.to_csv("elp_effects.csv", index=False)
pd.set_option("display.width", 200); print(out.round(4).to_string(index=False)); print("LRT seconds:", round(t_lrt, 1), "boundary:", bnd)
