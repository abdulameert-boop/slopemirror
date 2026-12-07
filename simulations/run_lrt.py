"""SlopeMirror vs LRT (profiled ML, chi-bar-square p-values) vs Swamy, all with BH at q = 0.1."""
import json, sys, time, zlib
import numpy as np
from scipy import stats
from multiprocessing import Pool
from slopemirror import gen, two_copies, mirror_stats, cond_pvalues, swamy, bh
from lrt import lrt_pvalues

base = dict(N=100, n=64, K=10, active=[0, 1, 2], ratio=0.01, design="orth", bdist="normal",
            edist="normal", cluster_het=False, q=0.1)
SC = {
 "A Baseline (Gaussian, homoscedastic)": {},
 "B Errors t3": dict(edist="t3"),
 "C Within-cluster heteroscedasticity": dict(edist="hetero"),
 "D Cluster heteroscedasticity": dict(cluster_het=True),
 "E Global null + cluster heteroscedasticity": dict(active=[], cluster_het=True),
}
M = ["SlopeMirror (self-normalised)", "SlopeMirror (Gaussian p-value)", "Swamy", "LRT (chi-bar-square)"]

def job(item):
    name, over = item
    cfg = dict(base); cfg.update(over); reps = int(sys.argv[1])
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    act = set(cfg["active"]); fdp = {m: [] for m in M}; tpp = {m: [] for m in M}
    t_sm = t_lrt = 0.0; bnd = 0
    for _ in range(reps):
        D, y = gen(cfg["N"], cfg["n"], cfg["K"], cfg["active"], cfg["ratio"], cfg["design"],
                   cfg["bdist"], cfg["edist"], cfg["cluster_het"], rng)
        t0 = time.time()
        th1, th2, a1, a2, s2 = two_copies(D, y, "S", rng, False)
        W, T, w, u1, u2, p1 = mirror_stats(th1, th2, a1, a2)
        x = w * u1 * u2
        p_sn = stats.norm.sf(x.sum(0) / np.sqrt((x ** 2).sum(0)))
        t_sm += time.time() - t0
        p_pv = cond_pvalues(T, w, u2, a1, p1, s2)
        p_sw = swamy(D, y)
        t0 = time.time(); p_lr, b = lrt_pvalues(D, y); t_lrt += time.time() - t0; bnd += b
        for m, p in zip(M, (p_sn, p_pv, p_sw, p_lr)):
            sel = set(bh(p, cfg["q"]).tolist())
            fdp[m].append(len(sel - act) / max(1, len(sel))); tpp[m].append(len(sel & act) / max(1, len(act)))
    return name, dict(fdr={m: float(np.mean(fdp[m])) for m in M}, power={m: float(np.mean(tpp[m])) for m in M},
                      sec_per_rep_slopemirror=t_sm / reps, sec_per_rep_lrt=t_lrt / reps,
                      lrt_null_slopes_at_boundary_per_rep=bnd / reps, reps=reps)

if __name__ == "__main__":
    with Pool(2) as p:
        res = dict(p.map(job, SC.items()))
    json.dump(res, open("lrt_compare.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
