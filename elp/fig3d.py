"""Two 3D figures: (1) ELP subject-specific slopes, shrunk with SlopeMirror variance estimates;
(2) power surfaces (theory) for SlopeMirror vs Swamy over N and slope-variance ratio."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import sys
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import real_data_slopemirror as R

# ---------- Figure 1: ELP slopes
class A: pass
a = A()
a.trials, a.items, a.subject, a.item, a.item_key = "trials_prepped.csv", "items.csv", "subject_id", "item", "Word"
a.rt, a.acc, a.lex, a.order, a.transform, a.y = "rt", "acc", "lex", "order", "log", None
a.covariates = ["Length", "OrthoN", "BigramLogFreq", "Capitalised", "VowelGroups", "PrevNonword"]
a.add_order, a.rt_min, a.rt_max, a.min_n = False, 200, 3000, 40
groups, covs, ids = R.prepare(a); K = len(covs)
res = R.slopemirror(groups, K, np.random.default_rng(1), "random")
fits = [R.ols(D, y) for D, y in groups]
th = np.array([f[0][1:K + 1] for f in fits]); ag = np.array([f[1][1:K + 1] for f in fits])
s2 = np.array([f[2] / f[3] for f in fits])
v = s2[:, None] * ag                                   # per-subject sampling variance (subject's own sigma^2)
g2 = np.clip(res["var_hat"], 0, None)
mu = th.mean(0)
shr = mu + g2 / (g2 + v) * (th - mu)                   # empirical-Bayes shrinkage toward the mean
pick = [covs.index("Length"), covs.index("VowelGroups"), covs.index("PrevNonword")]
lab = ["Length slope", "Syllable-proxy slope", "Previous-nonword slope"]
X = shr[:, pick]
fig = plt.figure(figsize=(8.2, 6.6)); ax = fig.add_subplot(projection="3d")
ax.scatter(*X.T, s=7, c="#2a6fdb", alpha=0.55, depthshade=True, label="814 participants (shrunk slopes)")
ax.scatter(*mu[pick], s=160, c="#d1495b", marker="*", label="average (fixed effect)")
for j, f in enumerate([ax.set_xlabel, ax.set_ylabel, ax.set_zlabel]):
    f(lab[j] + "\n(log RT per SD)", fontsize=9, labelpad=8)
ax.set_title("ELP: every participant has a different set of slopes\n"
             "(an intercept-only model would put all 814 points on the red star)", fontsize=11)
ax.view_init(elev=22, azim=-58); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig("fig3d_elp_slopes.png", dpi=200)

# ---------- Figure 2: power surfaces
alpha, n = 0.05, 64
v_half, v_full = 1 / (n / 2), 1 / n                  # slope sampling variance (sigma_eps = 1, s_z^2 = 1)
Ns = np.arange(20, 401, 10); rs = np.linspace(0, 0.02, 41)
NN, RR = np.meshgrid(Ns, rs)
z = stats.norm.ppf(1 - alpha)
P_sm = stats.norm.cdf((np.sqrt(NN) * RR * (1 - 1 / NN) - z * v_half) / np.sqrt((RR + v_half) ** 2 + RR ** 2))
P_sw = stats.chi2.sf(stats.chi2.ppf(1 - alpha, NN - 1) / (1 + RR / v_full), NN - 1)
fig = plt.figure(figsize=(8.6, 6.6)); ax = fig.add_subplot(projection="3d")
ax.plot_surface(NN, RR, P_sw, color="#9a9a9a", alpha=0.45, linewidth=0)
ax.plot_surface(NN, RR, P_sm, cmap="Blues", alpha=0.9, linewidth=0, vmin=-0.3, vmax=1)
ax.set_xlabel("Number of clusters N", labelpad=8); ax.set_ylabel("Slope variance / error variance", labelpad=10)
ax.set_zlabel("Power", labelpad=6); ax.set_zlim(0, 1)
ax.set_title("Price of exactness: SlopeMirror (blue) vs Swamy test (grey)\n"
             "theoretical power, n = 64 per cluster, alpha = 0.05, Gaussian homoscedastic errors", fontsize=10.5)
ax.view_init(elev=24, azim=-128)
fig.tight_layout(); fig.savefig("fig3d_power_surfaces.png", dpi=200)
print("ok", X.shape)
