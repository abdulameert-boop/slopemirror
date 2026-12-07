import json, sys, zlib
from multiprocessing import Pool
from slopemirror import run

base = dict(N=100, n=64, K=20, active=[0, 1, 2, 3, 4], ratio=0.25, design="orth",
            bdist="normal", edist="normal", q=0.1, interleave=False)
S = {
 "S1 baseline (orthogonal, Gaussian)": {},
 "S2 random effects t3": dict(bdist="t3"),
 "S3 random effects skewed": dict(bdist="skew"),
 "S4 errors t3": dict(edist="t3"),
 "S5 cluster heteroscedasticity": dict(cluster_het=True),
 "S6 within-cluster heteroscedasticity": dict(edist="hetero"),
 "S7 correlated design": dict(design="corr"),
 "S8 AR(1) errors, interleaved split": dict(design="corr", edist="ar1", interleave=True),
 "S9 AR(1) errors, block split": dict(design="corr", edist="ar1", interleave=False),
 "S10 global null": dict(active=[]),
 "S11 global null + cluster heteroscedasticity": dict(active=[], cluster_het=True),
 "S12 large K for mirror threshold": dict(n=128, K=40, active=list(range(15))),
}
def job(item):
    name, over = item
    cfg = dict(base); cfg.update(over)
    r = run(cfg, int(sys.argv[1]), seed=zlib.crc32(name.encode()))
    return name, {k: (list(v) if isinstance(v, tuple) else float(v)) for k, v in r.items()}

if __name__ == "__main__":
    import slopemirror
    with Pool(2) as p:
        res = dict(p.map(job, S.items()))
    json.dump(res, open("grid.json", "w"), indent=1)
    for k, v in res.items():
        print(k)
        for m, x in v.items():
            print("   ", m, x)
