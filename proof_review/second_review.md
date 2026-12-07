# Second review of the proofs (Supplement S1 / Appendix A)

Scope: Theorems 1, 2, 4 and 5, Propositions 3 and 6–8, and the refined power formula.
Each claim was checked analytically, and numerically where useful.
Earlier corrections from the first referee report (`referee_report.md`) are assumed to be in place.

## Verdict

The core results are correct:
- Theorem 1 (exact null symmetry with the split version);
- Theorem 2 (flip-sign property and knockoff+ FDR, under Gaussian errors with a diagonal slope block);
- Proposition 3 (conditional p-values with known σ²);
- the mean formula, the variance trace formula and the optimal weights.

Five gaps were found and fixed. One of them (item 1) changed the method's default and its recommendations.

## Findings

### 1. Serial correlation and the interleaved split (major; changes the default)

A2 assumes independent trial errors, but reaction-time errors are autocorrelated.

**Analysis.** Under H0, E[T | D] = Σ w_i Cov(e1_i, e2_i).
- With an odd/even split, every trial's lag-1 neighbours are in the other half.
- For a time-ordered covariate the products ℓ1_t ℓ2_s at short lags are positive, so the cross-half covariance is O(1) relative to Var(e). The bias in Z then grows like √N.
- A blocked split shares only the trials around the midpoint, so the covariance is O(1/n).

**Simulation** (`ar1_covariate_check.py`): N = 100, n = 128, AR(1) with φ = 0.5, 1,000 replicates. One-sided 5% null rejection rate:

| Covariate | Odd/even | Blocked |
|---|---|---|
| i.i.d. | 0.058 | 0.045 |
| drift (trial order) | **0.999** | 0.027 |
| blocks of 16 | **0.997** | 0.047 |

This explains the ELP trial-order discrepancy (odd/even Z = 9.7, blocked Z = −1.3).

**Action taken:**
- The package default is now `split="block"`, documented, with a unit test.
- Both manuscripts state the assumption.
- New Appendix A.9.
- The BRM recommendations were reversed. They had wrongly advised odd/even for time-varying covariates.

### 2. Theorem 4 proof used symmetry, but the statement claims none (moderate)

The Rademacher step needs symmetric errors.

**Fix.** A Lindeberg–Feller argument conditional on copy 2 does not need symmetry, and Σξ²/Σv → 1 follows by Chebyshev under bounded fourth moments.

**Simulation** (`skew_check.py`): centred exponential and log-normal errors gave a null rejection rate of 0.045–0.050 at N = 20 and 100.

### 3. Missing variance floor (minor)

The "exact order N⁻¹" of Σξ² needs inf Var(ε) > 0. This condition has been added.

### 4. Multiplicity claims (moderate)

**Growing K.** The claim "log K = o(N)" was unsupported. Uniform validity for growing K needs a self-normalised moderate-deviation result. The theorem is now stated for fixed K only.

**BH.** Asymptotic FDR control by BH on the self-normalised p-values needs non-negative or zero limiting null correlations (PRDS); otherwise BY is needed. This is now stated. The observed null correlations were between −0.06 and 0.03, and 0.66 for covariates correlated at 0.9.

### 5. Smaller points

- **Proof of Theorem 2.** The cross-moment remark now uses the fourth cumulant κ4 = Eε⁴ − 3σ⁴, and the cross term is shown to vanish under the diagonal block.
- **Proposition 8 (fission).** The copies are independent only under Gaussian errors. This is now stated.
- **A1 (omitted covariates).** An omitted covariate with a varying slope adds a component shared by both halves, which biases T_k when it is correlated with z_k. This is now part of A1.
- **Proposition 7.** s_k² is the partial within-cluster variance. The refined approximation is Z ≈ √N ρ / √(3ρ² + 2ρ + 1), derived for Gaussian b; for other distributions replace 3 by the kurtosis of b. It matched ELP (15.1 predicted vs 14.5 observed) and BLP (5.0 vs 4.6).
- **Undefined Z.** If Σx² = 0, Z is undefined. This is a null event for continuous errors; set Z = 0.

## Still recommended

An outside probabilist should read A.4 (the Lindeberg route) and A.9. The Shevtsova (2010) constant should be checked against the original.
