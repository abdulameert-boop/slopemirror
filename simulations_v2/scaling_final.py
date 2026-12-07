"""Scaling grid (N x n) with the FINAL package defaults (precision weights, automatic 2/4 blocks).
Grid: N in {50,100,200,400}, n in {32,64,128}; K = 10; q = .10; BH. Scenarios as in scaling.py."""
from pathlib import Path as _P; _HERE = _P(__file__).resolve().parent; _ROOT = _HERE.parent  # repository-relative paths
import json, sys, zlib, itertools, importlib.util
import numpy as np
from multiprocessing import Pool
_spec = importlib.util.spec_from_file_location("smpkg", str(_ROOT / 'package' / 'slopemirror' / '__init__.py'),
                                               submodule_search_locations=[str(_ROOT / 'package' / 'slopemirror')])
smpkg = importlib.util.module_from_spec(_spec); sys.modules["smpkg"] = smpkg; _spec.loader.exec_module(smpkg)
sys.path[0:0] = [str(_HERE), str(_ROOT / 'simulations_v2'), str(_ROOT / 'simulations'), str(_ROOT / 'elp')]
from fair_swamy import swamy_het
SCEN = {"null_between_het": dict(active=[], het=True, err="normal"),
        "null_within_het": dict(active=[], het=False, err="within"),
        "null_t3": dict(active=[], het=False, err="t3"),
        "power_homosc": dict(active=[0, 1, 2], het=False, err="normal")}
NS, NN = (50, 100, 200, 400), (32, 64, 128)
def gen(N, n, K, active, ratio, het, err, rng):
    D, Y = [], []
    for i in range(N):
        sig = np.exp(rng.normal(0, 0.5)) if het else 1.0
        Z = rng.standard_normal((n, K)); b = np.zeros(K)
        for k in active: b[k] = rng.normal(0, np.sqrt(ratio))
        if err == "t3": e = rng.standard_t(3, n) / np.sqrt(3)
        elif err == "within": e = rng.standard_normal(n) * np.sqrt(np.linspace(0.25, 1.75, n))
        else: e = rng.standard_normal(n)
        D.append(np.column_stack([np.ones(n), Z])); Y.append(rng.normal(0, .5) + Z @ (0.3 + b) + sig * e)
    return D, Y
def job(arg):
    sc, N, n, reps = arg
    c = SCEN[sc]; act = set(c["active"]); ratio = 0.01 * 64 / n
    rng = np.random.default_rng(zlib.crc32(f"final-{sc}-{N}-{n}".encode()))
    out = {"SlopeMirror": [[], []], "Robust test": [[], []]}; folds = set()
    for r in range(reps):
        D, Y = gen(N, n, 10, c["active"], ratio, c["het"], c["err"], rng)
        res = smpkg.select_random_slopes(D, Y, 10, q=0.1, seed=r); folds.add(res.info["folds"])
        for m, sel in (("SlopeMirror", res.selected), ("Robust test", smpkg.benjamini_hochberg(swamy_het(D, Y), 0.1))):
            s = set(np.where(sel)[0])
            out[m][0].append(float(len(s - act) > 0) if not act else len(s - act) / max(1, len(s)))
            out[m][1].append(len(s & act) / len(act) if act else 0.0)
    return dict(scenario=sc, N=N, n=n, reps=reps, folds=sorted(folds),
                **{f"{m}_err": float(np.mean(v[0])) for m, v in out.items()},
                **{f"{m}_power": float(np.mean(v[1])) for m, v in out.items()})
if __name__ == "__main__":
    reps = int(sys.argv[1])
    with Pool(2) as p:
        res = p.map(job, [(s, N, n, reps) for s, N, n in itertools.product(SCEN, NS, NN)], chunksize=1)
    json.dump(res, open(str(_HERE / 'scaling_final.json'), "w"), indent=1)
    for r in res: print(r)
