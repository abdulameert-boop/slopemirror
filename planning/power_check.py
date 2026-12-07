"""Check the sample-size approximation Z ~ sqrt(N) rho / sqrt(3 rho^2 + 2 rho + 1),
rho = sigma_k^2 * (n/2) * s_k^2 / sigma^2, against the observed Z in ELP and BLP (log RT, interleaved split).
For the corrected formula of the article (Supplement S5), pass the effective number of trials n - 2d as n.
n_participants(rho) prints Table 5 of the article.
s_k^2 is set to 1 (globally standardised covariates); with correlated covariates the partial variance is smaller,
so the approximation overstates Z for collinear covariates (length, syllables)."""
import json, numpy as np, pandas as pd, sys
def predict(N, n, s2k, sig2, s2=1.0):
    rho = s2k * (n / 2) * s2 / sig2
    return np.sqrt(N) * rho / np.sqrt(3 * rho**2 + 2 * rho + 1), rho
def n_participants(rho, power=0.8, alpha=0.05):
    from scipy.stats import norm
    target = norm.ppf(1 - alpha) + norm.ppf(power)
    return int(np.ceil((target * np.sqrt(3 * rho**2 + 2 * rho + 1) / rho) ** 2))
if __name__ == "__main__":
    for rho in (0.1, 0.25, 0.5, 1, 2, 5):
        print(f"rho={rho:5}: N for 80% power at alpha=.05 one-sided = {n_participants(rho)}")
