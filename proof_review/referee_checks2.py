"""Supplementary referee checks: (a) null W correlation in strongly non-orthogonal designs;
(b) version F with sigma_i^2 larger in small clusters."""
import numpy as np
import slopemirror as sm
from referee_checks import designs, simulate_y, stats_from
rng = np.random.default_rng(7)
Ws = []
for r in range(1500):
    D = designs(50, 12, 2, rng, corr=0.9)
    y = simulate_y(D, np.r_[1.0, 0, 0], "normal", rng)
    Ws.append(stats_from(D, y, "S", rng)[0])
Ws = np.array(Ws)
print("[C9] corr 0.9 design, both slopes null: corr(W1,W2)=%.3f, P(W1>0,W2>0)=%.3f (1/4 if flip-sign held)"
      % (np.corrcoef(Ws.T)[0, 1], np.mean((Ws[:, 0] > 0) & (Ws[:, 1] > 0))))
for N in (100, 400):
    Z = []
    for r in range(800):
        ns = np.where(np.arange(N) % 2 == 0, 6, 30)
        D = [designs(1, int(m), 1, rng)[0] for m in ns]
        sig = np.where(ns == 30, 0.5, 2.0)
        y = simulate_y(D, np.r_[1.0, 0.0], "normal", rng, sig)
        Z.append(stats_from(D, y, "F", rng)[2][0])
    print("[C10] F, sigma larger in SMALL clusters, N=%d: size(Z>1.645)=%.3f" % (N, np.mean(np.array(Z) > 1.645)))
