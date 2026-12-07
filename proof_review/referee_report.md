# Referee report: SlopeMirror, the model, method and Appendix A proofs

Material reviewed: `proofs_and_method.txt` (main text, algorithm, Appendix A: Lemmas ل.1–ل.3, results أ.1–أ.9, §أ.10–أ.11) and `slopemirror.py`.
Numerical checks: `referee_checks.py`, `referee_checks2.py`. Raw output is in `referee_checks_output.txt`.

Notation used below: `w` is normalised so that Σw = 1, `g_i = [(D_i'D_i)^{-1}]_{kk}`, and `d = 1+K+s`.

## 0. A structural fact the paper never states, and which simplifies several proofs

With π^(2) = w, the identity Σ_i w_i u_i^(2) = 0 gives

  T_k = Σ_i w_i u_ik^(1) u_ik^(2) = Σ_i w_i θ̂_ik^(1) u_ik^(2)   (exactly, under H0 and under H1).

So **T_k (and W_k) does not depend on π^(1) at all.** π^(1) only enters the denominator of Z_k. Three consequences follow:

- Step 1 of أ.7 is an identity that holds for any π^(1).
- The mean in أ.4 reduces to the closed form E T_k = σ_k² (1 − Σ_i w_i²). The π^(1) terms cancel: −Σ w_i π^(1)_i + Σ_j π^(1)_j w_j = 0.
- The output formula in the algorithm (line 74), σ̂²_k = T_k / Σ w_i(1 − 2π_i + ‖π‖²), is **exactly** unbiased when π is read as π^(2) = w, and biased when π is read as π^(1). The self-audit row "difference of order 1/N" (§أ.11) is therefore wrong: with π := w the difference is exactly zero, and with π := π^(1) it is an O(1/N) bias. Check C2 below confirms this.

## (a) Results table

| Result | Verdict | Issue | Concrete fix |
|---|---|---|---|
| A2 / أ.0 (conditioning structure) | Fixable gap | A2 conditions on b_i only. Strict exogeneity (أ.0) is stated as "ε independent of D". Every proof, however, needs the **conditional law of ε given (b, D, split)**. The two separate statements do not imply this jointly. Independence of the split from ε is never stated, but ل.2(a) and أ.1 use it. | Replace A2 with: "Conditionally on 𝔅 = σ({b_i}, {D_i}, split, {σ_i²}), the vectors ε_i are independent across i, and the entries of ε_i are independent and symmetric about 0. The split (and any random split seed) is independent of ε given ({b_i}, {D_i})." |
| A4 | Fixable gap | "يجب أن يكون نصفا Dᵢ كاملي الرتبة، أي nᵢ ≥ 2d". The "أي" ("i.e.") is wrong: n_i ≥ 2d is necessary, not sufficient. Halves of binary or discrete z can be rank-deficient, and in the code's `orth` design with the default interleaved split each half has rank 2 (see Code below). | Write: "each half D_i^(m) has full column rank d (which requires |I_i^(m)| ≥ d)". In F, require rank(D_i) = d and n_i ≥ d+1 (n_i > d for σ̂²). |
| A1 (hidden content) | Correct as stated, but strong | A1 forces the slope fixed effect to be the same in every cluster. Any cross-level interaction z_k × (cluster covariate) violates it. Under H0 the two copies then share a deterministic term α_ik − ᾱ_k, and T_k has a nonzero mean, which produces spurious selection. The sentence "بهذا تُمتص كل المتغيرات على مستوى العنقود في التقاطع" is true only for main effects. | Add after A1: "A1 excludes cross-level interactions between cluster-level covariates x_i and z_k." Optionally generalise: replace C^(m) by I − P^(m), with P^(m) the design-only weighted projection onto span{1, x}. The symmetry proof is unchanged, and π^(2) = w generalises to W(I−P^(2)) having 1 and x in its left null space. |
| ل.1 | Correct | Needs Z_i ⊂ columns of D_i and full rank of D_i^(m). Note that random slopes on V are harmlessly absorbed into α_i. | None beyond A4. |
| ل.2(a) | Fixable gap | Uses independence of the split from ε, which is not stated. | Covered by the new A2. |
| ل.2(b) | Correct only with known σ² | With σ̂², δ_i ~ N(0, σ̂²(D'D)^{-1}) and Cov(Lε+δ, Lε−δ \| 𝔅, σ̂²) = (σ² − σ̂²)(D_i'D_i)^{-1} ≠ 0, so the copies are **not** independent. | State ل.2(b) for known σ² only. |
| ل.3 | Correct | — | — |
| أ.1, version S | Correct, with the gap above | The proof is sound once ε is conditionally symmetric given (𝔅, ε^(2)), and w, π, s_k are 𝔅-measurable. The case where the split is random but independent of ε is covered by conditioning on the split. A split that depends on y is not covered. | Add "the split is independent of ε given (b, D)" to the statement. |
| أ.1, version F with estimated σ² (and main-text line 37) | **Wrong as stated** | Claim: "تقريبياً بخطأ من رتبة 1/√df". With σ̂² pooled, E[T_k \| σ̂²] ≈ (σ² − σ̂²) Σ w_i g_i(…), and the standardised shift is ≈ √N·\|σ̂²/σ² − 1\|/2 ~ N(0, 1/(2(n−d))). The error is therefore **O((n−d)^{-1/2}) uniformly in N; it does not vanish as N → ∞ with n fixed**. The shift is common to all k, so the null W's move together and flip-sign fails. Check C4: at n = 4 the size is 0.068 at both N = 100 and N = 1000, and Var Z ≈ 1.2. With σ_i² varying across clusters (C10) the size grows with N: 0.094 at N = 100, 0.146 at N = 400. | Replace with: "In version F the result is exact only for known σ² (and homoscedastic errors across all clusters). With a pooled σ̂² the copies are correlated, with covariance (σ² − σ̂²)(D_i'D_i)^{-1}. The resulting null distortion is of order (min_i n_i − d)^{-1/2} and does not vanish as N → ∞. Under cluster-specific σ_i² it grows like √N." Restrict all "default" recommendations to S. |
| أ.2 (flip-sign + knockoff+) | Correct, with fixable gaps | **Logic is correct.** C^(1) acts only within coordinate j, across clusters, so it is linear in e·j^(1). Weights are design-only. Under G1 and G2, e_ik^(1) is independent across (i, k) and of (e^(2), b). So φ_𝒮 preserves the joint law, and null W_j are fair coins independent of \|W\| and of the non-null W (Barber & Candès 2015, Lemma 1). Continuity gives W_j ≠ 0 a.s. (needs N ≥ 2, w > 0). The knockoff+ step correctly invokes BC Thm 2. **Gaps:** (i) Gaussianity is genuinely needed. For generic orthogonal designs with iid symmetric non-Gaussian ε, E[e_1 e_2³] = κ₄ Σ_t ℓ_1t ℓ_2t³ ≠ 0, so (e_1, e_2) is not equal in law to (−e_1, e_2) (C6). (ii) G2 is stronger than needed. (iii) The motivating example "كما في كثيرات الحدود المتعامدة للزمن" is wrong: polynomials orthogonal on the full cluster are not orthogonal on either half, whether odd/even or first/second half (verified: off-diagonals 0.11 to 0.44). (iv) σ_i² must be 𝔅-measurable or independent of ε. (v) The BC paraphrase is loose. (vi) Non-orthogonal designs break flip-sign: C9 gives corr(W1, W2) = 0.66 and P(both > 0) = 0.36 instead of 0.25. | Replace G2 with: "(G2′) for m = 1 (and for m = 2 only if unconditional independence of the W's is wanted), the K×K slope block of (D_i^(m)'D_i^(m))^{-1} is diagonal." Replace the example with: "e.g. designs in which each half contains a complete balanced replicate of an orthogonal design (orthogonality must hold within each half, not over the whole cluster)." Add: "Gaussianity cannot be dropped: for non-Gaussian errors uncorrelated projections are generally dependent and the coordinatewise flip is not law-preserving." BC wording: "M(t) = V⁺(t)/(1+V⁻(t)) is a supermartingale with respect to F_t = σ({V±(u)}_{u≤t}, \|W\|, W_{H1}), in which t̂ is a stopping time; E M(0) = E[X/(1+m−X)] ≤ 1 for X ~ Bin(m, ½)." |
| أ.3 (Gaussian p-values + BH) | Correct, with fixable gaps | (i) Exact only for **known** σ². Algorithm line 72 ("حين يُطلب ضمان دقيق") and `cond_pvalues` use the estimated s2, so neither S nor F is exact. In F with σ̂² it is not even asymptotically exact in N (see أ.1-F). (ii) Uniformity of p_k given (𝔅, e^(2)) holds **without** G2. G2 is needed only for copy 1, to get independence across k. (iii) Notation clash: "diag(a_ik^(1))" uses the same letter a as a_i = w_i u_ik^(2). (iv) Under cluster-specific σ_i², a common σ² makes the p-values invalid. | Restate: "If σ² is known, p_k \| (𝔅, e^(2)) ~ U(0,1) for every null k (no G2 needed). Under G2′ for copy 1, the p-values are conditionally independent given (𝔅, e^(2)), so BH gives FDR ≤ q\|H0\|/K." Add: "In version S with Gaussian homoscedastic errors and σ̂² pooled from half-residuals, T_k/√(σ̂² Σ a_i² g_i^(1)) \| 𝒢 ~ t_df exactly. Use t_df p-values (exact marginally). Because σ̂² is shared across k, BH then needs a PRDS argument; otherwise use BY." Rename the diagonal to g_ik^(1). |
| أ.4 (mean) | Correct | The general formula σ_k² Σ w_i(1 − π_i^(1) − π_i^(2) + Σ_j π_j^(1)π_j^(2)) is right; C2 confirms it with π^(1) ≠ π^(2) and with π^(2) uniform. Hidden assumptions: b·k independent of the designs, weights and split, with a common variance across i. A nonzero mean of b is harmless because centring removes it. **Main-text Proposition 3 and algorithm line 74 are only right with π := π^(2) = w.** | State: "with π^(2) = w/Σw, E T_k = σ_k²(Σw − Σw²/Σw), independent of π^(1)". In line 74 write π^(2) explicitly, or 1 − Σw_i² for normalised w. Add "b·k independent of {D_i} and of the split" to أ.4 and أ.8. |
| أ.5 (null variance, optimal w) | Correct | The trace formula Var(x'Ay) = tr(AΣ_yA'Σ_x) is correct, and C3 matches it to MC error. The approximation Σw²v1v2 has relative error 0.32 at N = 8 and 0.05 at N = 40, consistent with "O(max π)". The CS weights and the balanced-design SNR are correct to leading order under local alternatives. | Write "relative correction O(max_i π_i) when v_i are bounded above and below" and note that s_k uses the leading term only. |
| أ.6 (τ, S ≈ F) | Correct (algebra) | AM–GM is correct and the balanced S and F products are both 4σ⁴/(n²s⁴). The equivalence is first-order and assumes known σ² in F. | Add "for known σ²; with estimated σ² see the corrected أ.1-F". |
| أ.7 (self-normalised CLT) | Correct with fixable gaps; the Berry–Esseen paragraph overclaims | **Step 1** is an exact identity (see §0); ē^(1) uses π^(1) consistently with (M). **Step 2**: given 𝒢 = (𝔅, e^(2)), a is fixed and the ξ_i are independent, symmetric and continuous (density of ε, ℓ_i ≠ 0, a_i ≠ 0 a.s.), so the signs are iid Rademacher independent of \|ξ\|. Correct. **Step 3**: the Cauchy–Schwarz step and (M) are correct, and Slutsky is valid. **Lyapunov**: Σc_i³ ≤ max c_i is correct. **Berry–Esseen**: C ≤ 0.5600 for independent non-identically distributed summands is the correct Shevtsova (2010) constant. **But** (i) the bound is for the **oracle** Σξ_i/√Σξ_i², not for Z_k (whose denominator uses u^(1)), so it does not bound Z_k's error without an (M)-type remainder. (ii) It is **not computable from data**: ξ_i = a_i(θ̂_i^(1) − β_k) needs the unknown β_k. (iii) It is practically vacuous: 0.39–0.43 against an actual KS distance of 0.045–0.067 (C8). (iv) "دون أي افتراض على σᵢ²" overclaims. The result needs (L) and (M), and the sufficient conditions in "متى يتحقق الشرطان" need uniformly bounded 4th moments (so σ_i² bounded above), v_ik bounded away from 0 (so Σξ² ≍ N^{-1}), w_i ≍ 1/N uniformly, and a WLLN for the triangular array. (v) The theorem covers S only, yet the algorithm (line 71) advertises Z_k as heteroscedasticity-robust in both versions; C10 shows F fails. (vi) Main-text line 58 cites Giné–Götze–Mason (i.i.d. summands) and "مستقلة تقريباً". The appendix argument instead uses *exact* conditional independence plus Rademacher randomisation. | Replace the BE sentence with: "For the oracle statistic Z̃_k = Σξ_i/(Σξ_i²)^{1/2}, sup_x \|P(Z̃_k ≤ x \| 𝒢) − Φ(x)\| ≤ 0.56·max_i \|ξ_i\|/(Σξ_i²)^{1/2} (Shevtsova 2010). This quantity involves β_k and is not observable; the bound for Z_k requires in addition the (M) remainder." Replace "دون أي افتراض على σᵢ²" with "with σ_i² arbitrary subject to (L) and (M); sufficient: sup_i E[(e_ik^(1))^4 + (u_ik^(2))^4] < ∞, inf_i v_ik > 0, max_i w_i / min_i w_i = O(1)". Restrict to version S, or F with known σ². Replace the GGM citation with "conditional Rademacher symmetrisation". |
| "متى يتحقق الشرطان" | Correct in orders | max ξ² = o_p(N^{-1}) needs only uniform integrability of (u e)². The orders N^{-2} and N^{-1} for (M) are right. A lower bound on Σξ² is missing. | Add "and v_ik ≥ c > 0, so that Σξ_i² ≳ N^{-1}". |
| أ.8 (consistency) | Correct with gaps | The BH argument is correct: BH rejects every k with p_k ≤ q/K, i.e. Z_k ≥ Φ^{-1}(1 − q/K), for fixed K. c = 1 − Σw² > 0 (with π^(2) = w) unless all weight sits on one cluster. Missing assumptions: second moments of e (A2 allows Cauchy errors) for the numerator LLN, 4th moments of e for Σx² = O_p(N^{-1}), and b ⊥ D. If K grows, log K = o(N) is needed. | Add "sup_i E[(e_ik^(m))^4] < ∞, b·k ⊥ ({D_i}, split), K fixed (or log K = o(N))". Note that it does not cover knockoff+ (which needs ≥ 1/q discoveries). |
| أ.9 | Correct for fixed K | Independence of the null Z_k needs G2′ for **both** copies. The BY argument is fine because the BY bound uses only the null marginals. | State K fixed and G2′ for m = 1, 2. |
| Algorithm, derandomisation (line 73) | Unproven | The e-BH step (Ren & Barber 2024) needs e-values with E ≤ 1 under the null. This is true for knockoff+-based e-values under أ.2, but only asymptotically for SN or BH paths. | Say so explicitly, or restrict to the knockoff+ path under G1 and G2′. |

## Code (`slopemirror.py`)

What matches the proofs:

- `p2 = w` (normalised), so Σ w u2 = 0 holds as required by أ.7.
- w, π^(1) and s are computed from `a1`, `a2` only (diag((D'D)^{-1}), with σ² = 1), so they are design-only.
- T, W and Z_sn match the paper's definitions.
- In version F, `a1 = a2 = 2g` corresponds to τ = 1.

What does not match:

1. `make_design("orth")` combined with the default `interleave=True` makes every half rank-deficient: the Hadamard column 1 equals the intercept on even rows. `run()` then raises `LinAlgError: Singular matrix`. This means the orthogonal-design results (the only setting where أ.2 and أ.3 apply) are produced only with `interleave=False`. Make that explicit, or change the default for `orth`.
2. Version F uses the estimated `s2` both to generate δ and in `cond_pvalues`, so `KO_F`, `PV_F` and `SN_F` are not covered by any exact theorem (see أ.1-F).
3. `cond_pvalues` uses the pooled `s2` with a common σ² even when `cluster_het=True`, which violates the premise of أ.3.
4. π^(1) is irrelevant for `T` and `W` (§0). It affects only `Zsn`.

## (b) Numerical checks

`referee_checks.py` and `referee_checks2.py` call the paper's own `two_copies` and `mirror_stats`.

- **C1** (S, non-orthogonal correlated non-centred designs, all slopes null; 1500 reps): P(W>0) is between 0.487 and 0.504, the KS symmetry p-values for W and Z are 0.05 to 0.99, and the size of Z at 5% is 0.042 to 0.051. This holds for Gaussian errors, t3 errors with cluster-specific σ_i², and within-cluster heteroscedastic errors, at N = 50 and N = 200. It supports أ.1-S and أ.7-S.
- **C2** (أ.4; fixed designs, N = 15, σ_k² = 0.5, 60k reps): MC E[T] = 0.4342 (se 0.0011).
  - General formula: 0.4331.
  - Closed form σ²(1 − Σw²): 0.4331.
  - Line 74 with π = w: 0.4331.
  - Line 74 with π = π^(1): 0.4648 (wrong).
  - With π^(2) uniform: MC 0.4627 against the formula's 0.4614.
- **C3** (أ.5): MC Var against the trace formula: 1.476e-2 vs 1.469e-2 at N = 8, and 1.390e-3 vs 1.402e-3 at N = 40. The leading-order approximation Σw²v1v2 is off by +32% at N = 8 and +5% at N = 40.
- **C4** (F with pooled σ̂², Gaussian homoscedastic errors):

  | n | N | Var Z | size |
  |---|---|---|---|
  | 4 | 100 | 1.14 | 0.068 |
  | 4 | 1000 | 1.20 | 0.068 |
  | 6 | 100 | 1.09 | 0.055 |
  | 6 | 1000 | 1.12 | 0.063 |
  | 20 | 100 | 1.05 | 0.061 |
  | 20 | 1000 | 1.05 | 0.055 |

  The prediction 1 + 1/(2(n−d)) is 1.25, 1.125 and 1.03 for n = 4, 6 and 20. **The distortion does not vanish in N.**
- **C5/C10** (F, σ_i² tied to cluster size): the size is 0.03 (conservative) when σ is larger in big clusters. It is 0.094 at N = 100 and 0.146 at N = 400 when σ is larger in small clusters, i.e. it grows with N. Version S in the same setting gives 0.052 to 0.061.
- **C6** (non-Gaussian errors, generic orthogonal design, n = 6): E[e1 e2³] = +0.065 for uniform errors and +0.106 for Rademacher+jitter errors, matching κ₄Σℓ₁ℓ₂³. Under Gaussian errors it is ≈ 0. Gaussianity is therefore necessary in أ.2.
- **C7** (block-split Hadamard design, Gaussian errors, σ_i² heterogeneous across clusters): corr(sign W1, sign W2) = −0.004, corr(sign W1, |W2|) = −0.005, P(W>0) = 0.501. This is consistent with the flip-sign property.
- **C9** (z correlation 0.9, both slopes null): corr(W1, W2) = 0.66 and P(W1>0, W2>0) = 0.36 instead of 0.25. Flip-sign fails without G2.
- **C8** (S, t3 errors, cluster-specific σ_i²): the KS distance of Z from N(0,1) is 0.067 at N = 20 and 0.045 at N = 50, against an oracle BE bound of 0.43 and 0.39. The bound is valid but uninformative.

## (c) Overall verdict

**Minor-to-major revision.**

The core exact results hold. Null symmetry in version S (أ.1), the flip-sign property and knockoff+ under Gaussian errors with copy-wise orthogonal slope blocks (أ.2), and the known-σ² p-values (أ.3) are correct. The moment results (أ.4–أ.6) are correct. The self-normalised CLT (أ.7, version S) is correct under (L) and (M).

Required corrections:

1. Version F with estimated σ² is not "exact up to 1/√df". Its error is O((n−d)^{-1/2}) and does not vanish with N, and it is non-robust to σ_i² heterogeneity. Correct the main text (line 37), أ.1-F, ل.2(b), أ.3 and the algorithm's defaults.
2. The Berry–Esseen bound applies to an oracle statistic and is not computable from data.
3. "No assumption on σ_i²" must be replaced by the explicit moment and non-degeneracy conditions.
4. The orthogonal-polynomial example for G2 is wrong. G2 should be weakened to G2′, and the necessity of Gaussianity should be stated.
5. Line 74 and Proposition 3 must specify π = π^(2) = w. The self-audit row on the "1/N difference" should be corrected (§0).
6. Make the hidden conditions explicit: the split is independent of ε, ε's law is given conditionally on (b, D, split), b ⊥ D (for أ.4 and أ.8), error moments, full-rank halves rather than "i.e. n_i ≥ 2d", and no cross-level interactions.
7. Fix the code: `orth` with the default interleaved split is singular, and the p-values use an estimated σ².
