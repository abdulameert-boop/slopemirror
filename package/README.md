# slopemirror

Selecting random slopes in linear mixed models with false discovery rate (FDR) control.

For every candidate random slope, `slopemirror` splits each cluster's observations into two halves,
estimates the cluster-specific slope in each half by ordinary least squares, centres the estimates
across clusters and multiplies them. When the slope does not vary across clusters, the resulting
two-block statistic is **exactly symmetric about zero** when trial errors are independent and symmetric — whatever the
distribution of the random effects and whatever the (possibly cluster-specific) error variances (Theorem 1). When it does vary, the statistic's mean is
proportional to the slope variance. Symmetric statistics then feed a Benjamini–Hochberg or knockoff+
selection rule.

## What it guarantees, and what it costs

| | SlopeMirror | Likelihood-ratio test | Robust Swamy / Pesaran–Yamagata |
| --- | --- | --- | --- |
| Null symmetry / validity | exact in finite samples for two blocks (Theorem 1); self-normalised p-values asymptotic in N (Theorem 4) | asymptotic, needs normal random effects and one error variance | asymptotic |
| Error variance heterogeneity | allowed | not allowed | allowed |
| Fits the full mixed model | no (one OLS per half-cluster) | yes, once per slope | no |
| Power | lower: needs roughly twice the clusters | high | high |

Use it when error control must hold without distributional assumptions, or when the mixed model
does not converge. When its assumptions hold and power is the priority, a robust Swamy test is stronger.

## Install

```bash
pip install .            # from this folder; needs numpy and scipy only
```

## Quick start

```python
from slopemirror import select_random_slopes
res = select_random_slopes(designs, responses, K=8, names=my_names, q=0.1)
print(res.summary())
```

`designs[i]` is the `n_i × d` design of cluster `i`, rows in time order: column 0 is the intercept,
columns `1..K` the candidate random slopes, further columns optional within-cluster nuisance covariates.
`responses[i]` is the response vector.

### Modes

| `mode` | Use when | Guarantee |
| --- | --- | --- |
| `selfnorm` (default) | general use, N ≥ 100 clusters | asymptotic in N; no error-variance assumption |
| `selfnorm-by` | strongly correlated covariates | as above, FDR under arbitrary dependence |
| `gauss` | N < 100, homoscedastic Gaussian errors | exact only with known σ²; with estimated σ² (as here) approximate, t reference |
| `knockoff` | many candidate slopes, at least ~1/q truly active | exact FDR for Gaussian errors when the slope block of each half's (D'D)⁻¹ is diagonal (Thm A.2) |

### Rules that keep the guarantee

1. **Never put a function of the response in the design** (e.g. the previous trial's response time).
   With a split, its error leaks into the other half and creates false discoveries.
2. Each half must have full column rank: `n_i ≥ 2d + 2`; smaller clusters are dropped automatically.
3. Do not shrink the cluster-level estimates (no ridge): the guarantee needs plain OLS.
4. Whether a slope varies depends on the response scale (raw, log, inverse); report the scale used.
5. Use the default `split="block"` (first vs second half of each participant's trials). With serially correlated
   errors and a time-ordered covariate (trial number, practice, blocked conditions), odd/even (`"interleave"`) or
   random splits put neighbouring, correlated trials in different halves and can give false positives at any N.

## Tests

```bash
python -m pytest -q tests
```

## Citation

Manuscript in preparation: *Cross-fitted mirror statistics for selecting random slopes with false
discovery rate control in linear mixed models.*

## Licence

MIT

## Scope notes (from the independent review of the proofs)

* Only sample splitting (version S) is offered: data fission with an estimated error variance is **not** exact,
  and its error does not shrink as the number of clusters grows.
* Theorem A.2 needs Gaussian errors; null symmetry (Theorem A.1) does not.
* With non-orthogonal designs the null statistics of different slopes are correlated; use `selfnorm-by`.
* Cross-level interactions (slope means varying with cluster-level covariates) are outside the model.
* Every design column must be strictly exogenous: never a lagged response.
