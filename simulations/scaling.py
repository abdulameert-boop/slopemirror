"""Does the robust Swamy/PY test's size inflation shrink as N and n grow? And how does power compare?
Grid: N in {50,100,200,400}, n in {32,64,128}; K = 10; q = 0.1; BH for both methods.
Null scenarios report FWER (= FDR under the global null); the power scenario has 3 active slopes."""
import json, sys, zlib, itertools
import numpy as np
from scipy import stats
from multiprocessing import Pool
from slopemirror import gen, two_copies, mirror_stats, bh
from fair_swamy import swamy_het

SCEN = {
    "null_between_het": dict(active=[], cluster_het=True, edist="normal"),
    "null_within_het": dict(active=[], cluster_het=False, edist="hetero"),
    "null_t3": dict(active=[], cluster_het=False, edist="t3"),
    "power_homosc": dict(active=[0, 1, 2], cluster_het=False, edist="normal"),
}
NS, NN = (50, 100, 200, 400), (32, 64, 128)

def job(arg):
    sc, N, n, reps = arg
    cfg = SCEN[sc]; act = set(cfg["active"])
    ratio = 0.01 * 64 / n                       # keep the signal comparable across n (SNR ~ n * ratio)
    rng = np.random.default_rng(zlib.crc32(f"{sc}-{N}-{n}".encode()))
    out = {"SlopeMirror": [[], []], "Swamy-robust": [[], []]}
    for _ in range(reps):
        D, y = gen(N, n, 10, cfg["active"], ratio, "orth", "normal", cfg["edist"], cfg["cluster_het"], rng)
        th1, th2, a1, a2, s2 = two_copies(D, y, "S", rng, False)
        W, T, w, u1, u2, p1 = mirror_stats(th1, th2, a1, a2)
        x = w * u1 * u2
        ps = {"SlopeMirror": stats.norm.sf(x.sum(0) / np.sqrt((x ** 2).sum(0))), "Swamy-robust": swamy_het(D, y)}
        for m, p in ps.items():
            sel = set(bh(p, 0.1).tolist())
            out[m][0].append(float(len(sel - act) > 0) if not act else len(sel - act) / max(1, len(sel)))
            out[m][1].append(len(sel & act) / max(1, len(act)) if act else 0.0)
    return dict(scenario=sc, N=N, n=n, reps=reps,
                **{f"{m}_err": float(np.mean(v[0])) for m, v in out.items()},
                **{f"{m}_power": float(np.mean(v[1])) for m, v in out.items()})

if __name__ == "__main__":
    reps = int(sys.argv[1])
    grid = [(s, N, n, reps) for s, N, n in itertools.product(SCEN, NS, NN)]
    with Pool(2) as p:
        res = p.map(job, grid, chunksize=1)
    json.dump(res, open("scaling.json", "w"), indent=1)
    for r in res:
        print(r)
