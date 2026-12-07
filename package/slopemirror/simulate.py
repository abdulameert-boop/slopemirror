"""Data generator used in the tests and examples."""
import numpy as np

def simulate(N=100, n=64, K=10, active=(0, 1, 2), slope_var=0.05, het=False, seed=0):
    """Clusters with K candidate slopes; slopes in `active` have variance slope_var (error variance 1).
    het=True gives each cluster its own error variance (Gamma(1,1)). Returns designs, responses."""
    rng = np.random.default_rng(seed)
    designs, responses = [], []
    sd = np.zeros(K + 1); sd[0] = 1.0; sd[1 + np.asarray(active, int)] = np.sqrt(slope_var)
    for _ in range(N):
        D = np.column_stack([np.ones(n), rng.standard_normal((n, K))])
        b = sd * rng.standard_normal(K + 1)
        s = np.sqrt(rng.gamma(1.0, 1.0)) if het else 1.0
        designs.append(D); responses.append(D @ (np.r_[0.0, np.ones(K)] + b) + s * rng.standard_normal(n))
    return designs, responses
