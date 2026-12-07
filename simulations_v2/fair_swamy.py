"""Fair comparison: Swamy / Pesaran-Yamagata test with CLUSTER-SPECIFIC error variances
(standardised dispersion statistic, per slope), vs SlopeMirror self-normalised. BH at q = 0.1."""
import json, sys, zlib
import numpy as np
from scipy import stats
from multiprocessing import Pool
from slopemirror import gen, two_copies, mirror_stats, bh, ols

def swamy_het(D, y):
    """Per-slope dispersion test with unit-specific sigma_i^2 (Swamy 1970), standardised as in
    Pesaran & Yamagata (2008): each term is a squared t-statistic with df_i degrees of freedom."""
    fits = [ols(D[i], y[i]) for i in range(len(D))]
    th = np.array([f[0][1:] for f in fits]); a = np.array([f[1][1:] for f in fits])
    s2 = np.array([f[2] / f[3] for f in fits]); df = np.array([f[3] for f in fits], float)
    v = s2[:, None] * a
    wt = 1 / v; bar = (wt * th).sum(0) / wt.sum(0)
    z = (th - bar) ** 2 / v                                   # ~ t^2_df under H0 (approx., bar estimated)
    N = len(D)
    Ez = df / (df - 2); Vz = 2 * df ** 2 * (df - 1) / ((df - 2) ** 2 * (df - 4))
    stat = (z.sum(0) - Ez.sum() * (N - 1) / N) / np.sqrt(Vz.sum())
    return stats.norm.sf(stat)

SC = {
 "A Gaussian homoscedastic": {},
 "B Errors t3": dict(edist="t3"),
 "C Within-cluster heteroscedasticity": dict(edist="hetero"),
 "D Between-cluster heteroscedasticity": dict(cluster_het=True),
 "E Global null + between-cluster het.": dict(active=[], cluster_het=True),
 "F Global null + within-cluster het.": dict(active=[], edist="hetero"),
 "G Global null + errors t3": dict(active=[], edist="t3"),
}
base = dict(N=100, n=64, K=10, active=[0, 1, 2], ratio=0.01, design="orth", bdist="normal",
            edist="normal", cluster_het=False, q=0.1)

def job(item):
    name, over = item; cfg = dict(base); cfg.update(over); reps = int(sys.argv[1])
    rng = np.random.default_rng(zlib.crc32(name.encode())); act = set(cfg["active"])
    out = {m: [[], []] for m in ("SlopeMirror", "Swamy-het (PY)")}
    for _ in range(reps):
        D, y = gen(cfg["N"], cfg["n"], cfg["K"], cfg["active"], cfg["ratio"], cfg["design"],
                   cfg["bdist"], cfg["edist"], cfg["cluster_het"], rng)
        th1, th2, a1, a2, s2 = two_copies(D, y, "S", rng, False)
        W, T, w, u1, u2, p1 = mirror_stats(th1, th2, a1, a2)
        x = w * u1 * u2
        ps = {"SlopeMirror": stats.norm.sf(x.sum(0) / np.sqrt((x ** 2).sum(0))), "Swamy-het (PY)": swamy_het(D, y)}
        for m, p in ps.items():
            sel = set(bh(p, cfg["q"]).tolist())
            out[m][0].append(len(sel - act) / max(1, len(sel))); out[m][1].append(len(sel & act) / max(1, len(act)))
    return name, {m: dict(fdr=float(np.mean(v[0])), power=float(np.mean(v[1]))) for m, v in out.items()}

if __name__ == "__main__":
    with Pool(2) as p:
        res = dict(p.map(job, SC.items()))
    json.dump(res, open("fair_swamy.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:42s}", "  ".join(f"{m}: FDR {d['fdr']:.3f} power {d['power']:.2f}" for m, d in v.items()))
