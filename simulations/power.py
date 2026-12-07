"""Per-test power at alpha = 0.05 for an active slope: simulation vs closed-form theory."""
import json, zlib
import numpy as np
from scipy import stats
from multiprocessing import Pool
from slopemirror import gen, two_copies, mirror_stats, cond_pvalues, swamy

ALPHA = 0.05
def one(cfg, rng):
    D, y = gen(cfg["N"], 64, 10, [0], cfg["ratio"], "orth", "normal", "normal", False, rng)
    out = {}
    for ver in ("S", "F"):
        th1, th2, a1, a2, s2 = two_copies(D, y, ver, rng, False)
        W, T, w, u1, u2, p1 = mirror_stats(th1, th2, a1, a2)
        out["PV_" + ver] = cond_pvalues(T, w, u2, a1, p1, s2)[0]
        x = w * u1 * u2
        out["SN_" + ver] = stats.norm.sf(x.sum(0) / np.sqrt((x ** 2).sum(0)))[0]
    out["Swamy"] = swamy(D, y)[0]
    return out

def theory(N, ratio, v=1 / 32):
    mu = ratio * (1 - 1 / N)
    ours = stats.norm.cdf((np.sqrt(N) * mu - stats.norm.ppf(1 - ALPHA) * v) / np.sqrt((ratio + v) ** 2 + ratio ** 2))
    c = stats.chi2.ppf(1 - ALPHA, N - 1)
    sw = stats.chi2.sf(c / (1 + ratio / v), N - 1)
    return float(ours), float(sw)

def job(arg):
    N, ratio, reps = arg
    rng = np.random.default_rng(zlib.crc32(f"{N}-{ratio}".encode()))
    rej = {m: 0 for m in ("PV_S", "PV_F", "SN_S", "SN_F", "Swamy")}
    for _ in range(reps):
        o = one(dict(N=N, ratio=ratio), rng)
        for m in rej:
            rej[m] += o[m] < ALPHA
    th = theory(N, ratio)
    return dict(N=N, ratio=ratio, **{m: r / reps for m, r in rej.items()}, theory_ours=th[0], theory_swamy=th[1])

if __name__ == "__main__":
    grid = [(N, r, 400) for N in (50, 100, 200) for r in (0.0, 0.0025, 0.005, 0.01, 0.02)]
    with Pool(2) as p:
        res = p.map(job, grid)
    json.dump(res, open("power.json", "w"), indent=1)
    for r in res:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
