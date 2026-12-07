"""Referee numerical checks for SlopeMirror proofs. Run: python3 referee_checks.py"""
import numpy as np
from scipy import stats
import slopemirror as sm

rng = np.random.default_rng(12345)


def designs(N, n, K, rng, corr=0.3):
    """Non-orthogonal designs with intercept, correlated non-centred slopes."""
    out = []
    for _ in range(N):
        z = rng.multivariate_normal(np.ones(K), (1 - corr) * np.eye(K) + corr, size=n)
        out.append(np.column_stack([np.ones(n), z]))
    return out


def simulate_y(D, bsd, edist, rng, sig=None):
    y = []
    for i, Di in enumerate(D):
        n, p = Di.shape
        b = bsd * rng.standard_normal(p)
        s = 1.0 if sig is None else sig[i]
        if edist == "normal":
            e = rng.standard_normal(n)
        elif edist == "t3":
            e = rng.standard_t(3, n) / np.sqrt(3)
        elif edist == "hetero":
            e = np.sqrt(np.linspace(0.25, 1.75, n)) * rng.standard_normal(n)
        elif edist == "laplace":
            e = rng.laplace(size=n) / np.sqrt(2)
        y.append(Di @ (np.ones(p) + b) + s * e)
    return y


def stats_from(D, y, ver, rng):
    th1, th2, a1, a2, s2 = sm.two_copies(D, y, ver, rng, True)
    W, T, w, u1, u2, p1 = sm.mirror_stats(th1, th2, a1, a2)
    x = w * u1 * u2
    Z = x.sum(0) / np.sqrt((x ** 2).sum(0))
    return W, T, Z, w, p1, a1, a2


def check_null_symmetry():
    print("\n[C1] Null symmetry, version S, non-orthogonal designs (all K slopes null)")
    K = 3
    for edist, het in [("normal", False), ("t3", True), ("hetero", True)]:
        for N in (50, 200):
            Ws, Zs = [], []
            for r in range(1500):
                D = designs(N, 12, K, rng)
                sig = np.sqrt(rng.gamma(1, 1, N)) if het else None
                bsd = np.r_[1.0, np.zeros(K)]
                y = simulate_y(D, bsd, edist, rng, sig)
                W, T, Z, *_ = stats_from(D, y, "S", rng)
                Ws.append(W); Zs.append(Z)
            Ws = np.array(Ws); Zs = np.array(Zs)
            corrW = np.corrcoef(Ws[:, 0], Ws[:, 1])[0, 1]
            print(f"  e={edist:6s} clusterhet={het!s:5s} N={N:3d}: P(W>0)={np.mean(Ws>0):.3f} "
                  f"KS-sym p(W1)={stats.ks_2samp(Ws[:,0], -Ws[:,0]).pvalue:.2f} "
                  f"KS-sym p(Z1)={stats.ks_2samp(Zs[:,0], -Zs[:,0]).pvalue:.2f} "
                  f"size(Z>1.645)={np.mean(Zs>1.645):.3f} corr(W1,W2)={corrW:.3f}")


def check_mean_formula():
    print("\n[C2] Prop A.4 mean under alternative, fixed designs (conditional on D), sigma_k^2=0.5")
    N, n, K = 15, 10, 1
    D = designs(N, n, K, rng)
    s2k = 0.5
    reps = 60000
    Ts, Tu = [], []
    for r in range(reps):
        y = simulate_y(D, np.r_[1.0, np.sqrt(s2k)], "normal", rng)
        th1, th2, a1, a2, _ = sm.two_copies(D, y, "S", rng, True)
        W, T, w, u1, u2, p1 = sm.mirror_stats(th1, th2, a1, a2)
        Ts.append(T[0])
        # variant with pi2 = uniform (not w) to test the general formula
        pu = np.full((N, 1), 1 / N)
        u2u = th2 - (pu * th2).sum(0)
        Tu.append((w * u1 * u2u).sum(0)[0])
    w = w[:, 0]; p1 = p1[:, 0]; p2 = w
    f_gen = s2k * np.sum(w * (1 - p1 - p2 + np.sum(p1 * p2)))
    f_closed = s2k * (1 - np.sum(w ** 2))
    f_alg = s2k * np.sum(w * (1 - 2 * w + np.sum(w ** 2)))
    f_main_p1 = s2k * np.sum(w * (1 - 2 * p1 + np.sum(p1 ** 2)))
    se = np.std(Ts) / np.sqrt(reps)
    print(f"  pi1!=pi2=w : MC E[T]={np.mean(Ts):.4f} (se {se:.4f}); A.4 formula={f_gen:.4f}; "
          f"closed form s2(1-sum w^2)={f_closed:.4f}; algorithm line-74 with pi=w: {f_alg:.4f}; "
          f"with pi=pi1: {f_main_p1:.4f}")
    pu = np.full(N, 1 / N)
    f_gen_u = s2k * np.sum(w * (1 - p1 - pu + np.sum(p1 * pu)))
    print(f"  pi2=uniform: MC E[T]={np.mean(Tu):.4f} (se {np.std(Tu)/np.sqrt(reps):.4f}); A.4 formula={f_gen_u:.4f}")


def check_variance_formula():
    print("\n[C3] Prop A.5 null variance, fixed designs, Gaussian errors sigma^2=1")
    for N in (8, 40):
        n, K = 10, 1
        D = designs(N, n, K, rng)
        reps = 60000
        Ts = []
        for r in range(reps):
            y = simulate_y(D, np.r_[1.0, 0.0], "normal", rng)
            th1, th2, a1, a2, _ = sm.two_copies(D, y, "S", rng, True)
            W, T, w, u1, u2, p1 = sm.mirror_stats(th1, th2, a1, a2)
            Ts.append(T[0])
        w = w[:, 0]; p1 = p1[:, 0]; v1 = a1[:, 0]; v2 = a2[:, 0]
        C1 = np.eye(N) - np.outer(np.ones(N), p1); C2 = np.eye(N) - np.outer(np.ones(N), w)
        Wm = np.diag(w)
        tr = np.trace(Wm @ C2 @ np.diag(v2) @ C2.T @ Wm @ C1 @ np.diag(v1) @ C1.T)
        approx = np.sum(w ** 2 * v1 * v2)
        print(f"  N={N:3d}: MC Var(T)={np.var(Ts):.3e}; trace formula={tr:.3e}; "
              f"approx sum w^2 v1 v2={approx:.3e} (rel. err {approx/tr-1:+.3f}; max pi={max(w.max(),p1.max()):.3f})")


def check_F_estimated_sigma():
    print("\n[C4] Version F with pooled estimated sigma^2 (homoscedastic Gaussian, null slope)")
    K = 1
    for n in (4, 6, 20):
        for N in (100, 1000):
            Zs = []
            reps = 1500 if N == 100 else 600
            for r in range(reps):
                D = designs(N, n, K, rng)
                y = simulate_y(D, np.r_[1.0, 0.0], "normal", rng)
                W, T, Z, *_ = stats_from(D, y, "F", rng)
                Zs.append(Z[0])
            Zs = np.array(Zs)
            d = K + 1
            print(f"  n={n:2d} N={N:4d}: Var(Z)={np.var(Zs):.3f} (predicted 1+1/(2(n-d))={1+1/(2*(n-d)):.3f}); "
                  f"size(Z>1.645)={np.mean(Zs>1.645):.3f}")


def check_F_cluster_het():
    print("\n[C5] Version F, cluster-specific sigma_i^2 correlated with n_i (outside A2-F, but algorithm "
          "claims default SN is robust)")
    K = 1
    for N in (100, 400):
        Zs, ZsS = [], []
        for r in range(800):
            ns = np.where(np.arange(N) % 2 == 0, 6, 30)
            D = [designs(1, int(m), K, rng)[0] for m in ns]
            sig = np.where(ns == 30, 2.0, 0.5)
            y = simulate_y(D, np.r_[1.0, 0.0], "normal", rng, sig)
            Zs.append(stats_from(D, y, "F", rng)[2][0])
            ZsS.append(stats_from(D, y, "S", rng)[2][0])
        print(f"  N={N}: size(Z>1.645) F={np.mean(np.array(Zs)>1.645):.3f}  S={np.mean(np.array(ZsS)>1.645):.3f}")


def check_nonGaussian_flip():
    print("\n[C6] Is Gaussianity needed in Thm A.2? Generic orthogonal design, iid symmetric non-Gaussian errors")
    n = 6
    A = rng.standard_normal((n, 3)); A[:, 0] = 1.0
    Q, _ = np.linalg.qr(A)  # orthonormal columns incl. constant direction
    L = Q.T  # D'D = I so L = D'
    reps = 2_000_000
    for name, gen in [("uniform", lambda s: rng.uniform(-np.sqrt(3), np.sqrt(3), s)),
                      ("Rademacher+jitter", lambda s: np.sign(rng.standard_normal(s)) + 0.05 * rng.standard_normal(s)),
                      ("normal", lambda s: rng.standard_normal(s))]:
        eps = gen((reps, n))
        e = eps @ L.T
        m = np.mean(e[:, 1] * e[:, 2] ** 3)
        se = np.std(e[:, 1] * e[:, 2] ** 3) / np.sqrt(reps)
        k4 = np.mean(eps ** 4) - 3
        theory = k4 * np.sum(L[1] * L[2] ** 3)
        print(f"  {name:18s}: E[e1 e2^3]={m:+.5f} (se {se:.5f}); theory kappa4*sum l1 l2^3={theory:+.5f} "
              f"(must be 0 under the flip e1->-e1)")


def check_orth_flip():
    print("\n[C7] Orthogonal (block-split Hadamard) design, Gaussian: null W signs independent?")
    cfg = dict(N=30, n=16, K=3, active=[], ratio=0.0, design="orth", bdist="normal", edist="normal",
               interleave=False)
    Ws = []
    for r in range(3000):
        D, y = sm.gen(cfg["N"], cfg["n"], cfg["K"], [], 0.0, "orth", "normal", "normal", True, rng)
        th1, th2, a1, a2, _ = sm.two_copies(D, y, "S", rng, False)
        Ws.append(sm.mirror_stats(th1, th2, a1, a2)[0])
    Ws = np.array(Ws)
    s = np.sign(Ws)
    print(f"  corr(sign W1, sign W2)={np.corrcoef(s[:,0], s[:,1])[0,1]:+.3f}, "
          f"corr(sign W1, |W2|)={np.corrcoef(s[:,0], np.abs(Ws[:,1]))[0,1]:+.3f}, P(W>0)={np.mean(Ws>0):.3f}")


def check_berry_esseen():
    print("\n[C8] Self-normalised Z at small N (S, t3 errors, cluster het): KS distance to N(0,1) and oracle BE bound")
    K = 1
    for N in (20, 50):
        Zs, bes = [], []
        for r in range(3000):
            D = designs(N, 12, K, rng)
            sig = np.sqrt(rng.gamma(1, 1, N))
            y = simulate_y(D, np.r_[1.0, 0.0], "t3", rng, sig)
            th1, th2, a1, a2, _ = sm.two_copies(D, y, "S", rng, True)
            W, T, w, u1, u2, p1 = sm.mirror_stats(th1, th2, a1, a2)
            x = w * u1 * u2
            Zs.append(x.sum(0)[0] / np.sqrt((x ** 2).sum(0))[0])
            # oracle xi uses e1 = theta1 - beta_k (beta_k = 1 known only in simulation)
            xi = (w * u2)[:, 0] * (th1[:, 0] - 1.0)
            c = np.abs(xi) / np.sqrt(np.sum(xi ** 2))
            bes.append(0.56 * c.max())
        ks = stats.kstest(Zs, "norm").statistic
        print(f"  N={N}: KS(Z, N(0,1))={ks:.3f}; oracle bound 0.56*E[max c]={np.mean(bes):.3f}; "
              f"size={np.mean(np.array(Zs)>1.645):.3f}")


if __name__ == "__main__":
    check_null_symmetry()
    check_mean_formula()
    check_variance_formula()
    check_F_estimated_sigma()
    check_F_cluster_het()
    check_nonGaussian_flip()
    check_orth_flip()
    check_berry_esseen()
