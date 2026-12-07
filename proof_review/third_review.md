# Third review: the M-block statistic (Proposition 10)

## Finding

In package versions up to 0.3.0, `multifold_statistics` computed each pair's quantities from all M blocks, including the two blocks of the pair itself:

- the precision weights,
- the centring weights,
- the slope-variance pilot τ.

Under H0, the weight w_i^(ml) is therefore correlated with u_i^(m) u_i^(l), so E[T_M] ≠ 0. The bias is O(1/n) per cluster: it vanishes asymptotically in n, but it is avoidable.

## Fix (version 0.3.1)

For each pair (m, l), the weights, centring weights and τ pilot are computed only from the other M − 2 blocks. Given σ(𝔅, ε^(o) : o ∉ {m, l}) the weights are then constants, and e^(m) and e^(l) are independent and mean zero, so every pair term has conditional mean zero. This proves Proposition 10(a) for any error distribution, with M ≥ 4 required.

## Re-run

`power_v3.py` with 400 replicates, N = 60, n = 200, K = 4. Cells show FDR / power.

| Scenario | 4 blocks, v0.3.0 | 4 blocks, v0.3.1 | 2 blocks |
|---|---|---|---|
| A: 2 varying slopes | .031 / .69 | .030 / .689 | .050 / .656 |
| B: heteroscedastic | — | .032 / .81 | .051 / .775 |
| C: global null, heteroscedastic | — | .040 | .055 |
| D: global null, t3 errors | — | .060 | .090 |
| E: AR(1) + time covariate | .048 | .058 | .128 |

**Bug in the test script.** Before this run, the "2 blocks" label in `power_v3.py` used `folds="auto"`, which selects 4 blocks for these designs. It now passes `folds=2` explicitly.

## Still for an outside probabilist

- The oracle-replacement step in the proof of Proposition 10(b).
- The boundary counting in Propositions 9 and 13.
