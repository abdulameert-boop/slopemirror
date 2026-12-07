# slopemirror

**Selecting random slopes with false discovery rate control**

This repository contains the `slopemirror` Python package (version 0.3.1) and all scripts and raw results behind the tables and figures of:

> Abd Ali, A. T., & Bandar, A. A. T. (submitted). Which effects vary across participants? Selecting random slopes with false discovery rate control. *Behavior Research Methods*.

SlopeMirror decides which effects vary across participants, and therefore need random slopes in a linear mixed model, while controlling the false discovery rate across all candidate slopes. Each participant's trials are split into contiguous blocks, the participant's slopes are estimated in each block, and the products of the centred estimates are summed into a self-normalised statistic. No mixed model has to be fitted.

## Installation

The package needs only NumPy and SciPy (pandas for `designs_from_dataframe`).

```bash
cd package
pip install -e .
pytest -q tests          # 9 tests
python examples/quickstart.py
```

The worked example in the Tutorial section of the article reproduces exactly (Z = 5.66 for `x1`, estimated variance 0.169).

## Repository contents

| Folder | Contents |
|---|---|
| `package/` | The `slopemirror` package (0.3.1), unit tests and a quick-start example |
| `simulations_v2/` | All simulations reported in the article (version 0.3.1) and their raw JSON output |
| `elp/` | English Lexicon Project: parser, covariates, analysis, subsamples, item norms and results |
| `blp/` | British Lexicon Project: preparation script and results (no data, see below) |
| `planning/` | `power_check.py`, the sample-size formula (Table 5) |
| `proof_review/` | Record of the internal checks of the proofs and their numerical checks (Supplement S2) |
| `simulations/` | Earlier simulations (package versions before 0.3); kept for transparency, not reported |

## Which script produces which result

Each simulation script takes the number of replicates as its first argument and writes its JSON next to itself.

| Result in the article | Script | Output |
|---|---|---|
| Table 2, Supplement Table S3.1 | `simulations_v2/sim_v2.py 300` | `sim_v2.json` |
| Table 3, Supplement Table S3.2 | `simulations_v2/power_v3.py 400` | `power_v3.json` |
| Supplement Table S3.3 | `proof_review/ar1_covariate_check.py` | `ar1_covariate_check.json` |
| Supplement Table S3.4 (stress battery) | `simulations_v2/stress.py 300` | `stress.json` |
| Figure 1, Supplement Table S3.5 | `simulations_v2/scaling_final.py 300` | `scaling_final.json` |
| Table 4 (plasmode, real ELP noise) | `simulations_v2/plasmode.py 200` | `plasmode.json` |
| Tables 6 and 8, Supplement Table S4.1; Table 7, SlopeMirror columns | `simulations_v2/real_v3.py` | `real_v3.json` |
| Table 7, robust test and LRT columns | `elp/elp_subsample_freq.py` | `elp_subsample_freq.json` |
| Table 5 (sample size) | `planning/power_check.py` | printed |
| Earlier LRT with a common error variance (.41) | `simulations/run_lrt.py` | `lrt_compare.json` |

The SlopeMirror columns stored in `elp_subsample_freq.json` come from an earlier package version and are not reported. The robust test and the LRT do not depend on the package version.

`plasmode_fixednoise_old.py` is the first, flawed version of the plasmode study (one fixed noise realisation). It is kept for transparency and is not reported (Supplement S3).

The simulations are seeded. Re-running `stress.py 300` and `power_v3.py 400` reproduces the stored JSON files exactly.

## Data

The real-data scripts read prepared trial files from `data/elp/` and `data/blp/`, which are not included.

**English Lexicon Project (ELP)** (Balota et al., 2007; https://osf.io/n63s2). The trial-level file (about 2.7 million rows) is not included because of its size.
1. Download the raw lexical-decision files and unzip them.
2. Run `elp/parse_elp.py`, then `elp/elp_covariates.py`, which writes `trials_placebo.csv`.
3. Put `trials_placebo.csv` in `data/elp/`.

`elp/items_official.csv` contains the ELP item norms (from https://github.com/dmbates/EnglishLexicon.jl) merged with the item placebo.

**British Lexicon Project (BLP)** (Keuleers et al., 2012; https://osf.io/b5sdk). The BLP data are licensed CC BY-NC-SA 4.0 and are **not** redistributed here.
1. Download `blp-trials.txt.zip` and `blp-stimuli.txt.zip` from OSF and unzip them.
2. Run `python blp/prep_blp.py <folder with blp-trials.txt and blp-stimuli.txt>`.
3. Put `blp_trials_prepped.csv` and `blp_items.csv` in `data/blp/`.

`elp/elp_subsample_freq.py` reads `trials_placebo.csv` from the current folder; run it from `data/elp/`.

## Version history

- **0.3.1** (all reported results): the four-block statistic computes each pair's weights, centring and pilot variance from the other two blocks, so its null mean is exactly zero (Proposition 10(a); `proof_review/third_review.md`). Four blocks are used only when they are more efficient than two. Adds `lrt_select()` and `lrt_full()`.
- **0.3.0**: precision weights from the second block, common item split (`halves=`), stability over splits (`n_splits=`), median aggregation, automatic number of blocks.
- **0.2.0**: `designs_from_dataframe()` for long-format data.

## About the proof checks

The files in `proof_review/` record internal checks of the proofs made during the project. They are not independent peer review. As stated in the article, the authors used Claude (Anthropic) to derive and check the proofs, write the package and simulation code, and run the analyses.

## Citation

Please cite the article above and the archived software (see `CITATION.cff`).

## Licence

MIT. See `LICENSE`.

## Contact

Ahmed Turki Abd Ali, Department of Statistics, College of Administration and Economics, University of Kerbala, Iraq. Ahmed.turki@uokerbala.edu.iq
