# AGENTS.md — Agent & Developer Guide

## 1. Project Overview & Context

This repository contains the codebase and research for the **Credit Model Drift Detection** final project.
The goal of the project is to evaluate whether conventional drift monitoring metrics (Population Stability Index / PSI, two-sample Kolmogorov-Smirnov / KS test) reliably anticipate credit model performance degradation (AUC drops), using statistical inference (bootstrap, jackknife, MLE logistic regression, and Bayesian Beta-Binomial models).

- **Data Source:** Lending Club loan dataset (Kaggle), cleaned and partitioned chronologically.
- **Key Question:** Do statistical drift metrics reliably signal model degradation, and how sound are fixed thresholds (e.g. $PSI > 0.25$)?

---

## 2. Technology Stack & Environment

Agents and contributors working in this repository must adhere to the following stack:

* **Python:** `3.12+`
* **Package & Environment Manager:** `uv`
* **Data Processing:** `polars` (>= 2.2.0). **Do NOT use pandas.** Always use native Polars expressions and data structures (`pl.DataFrame`, `pl.Series`).
* **Statistics & Numerics:** `scipy` (>= 1.18.1), `numpy` (>= 2.5)
* **Testing:** `pytest` (>= 9.2.0)

### Essential Commands
```bash
# Sync / install environment
uv sync

# Run tests
uv run pytest

# Execute a Python script
uv run python path/to/script.py

# Run the full drift analysis (writes results/)
uv run python src/evaluation/run_analysis.py

# Run the scenario detector/AUC study on both sources (regenerates scenarios)
uv run python src/evaluation/run_scenarios.py

# Reuse generated scenario CSVs instead of regenerating them
uv run python src/evaluation/run_scenarios.py --skip-generate

# Standalone generator: writes validation_B scenarios to the given directory
uv run python -m drift.simulate --output-dir src/data/scenarios/validation
```

---

## 3. Data & Partition Strategy

The cleaned dataset spans loans from `2008-06-01` to `2013-05-01` (`tag = 2008_2013`) and is split chronologically by `issue_d`:

| Dataset Path | Time Window | Observations | Role in Project |
|---|---|---|---|
| `src/data/credito_2008_2013_train.csv` | 2008-06-01 – 2012-12-01 | 92,095 (~70%) | **Baseline / Reference Population (Expected)** |
| `src/data/credito_2008_2013_test.csv` | 2013-01-01 – 2013-04-01 | 32,125 (~24%) | **Monitoring Window 1 (Actual)** |
| `src/data/credito_2008_2013_validation.csv` | 2013-05-01 | 10,350 (~8%) | **Monitoring Window 2 (Actual)** |

### Direct Dataset Focus Rule
* In credit risk drift detection, **the Reference population is `train`**.
* All standard drift comparisons must be performed directly against `train`:
  1. `train` (reference) vs `test` (actual)
  2. `train` (reference) vs `validation` (actual)
* **Never evaluate only `test` vs `validation` for model drift.** Consecutive months in 2013 look stable relative to each other ($PSI < 0.04$), but both have drifted significantly from the 2008–2012 training distribution (e.g. `int_rate` $PSI = 0.265$ against `train`).

---

## 4. Repository Structure

```text
├── AGENTS.md                          # This agent guide
├── readme.md                          # Project proposal, roadmap and deliverables
├── pyproject.toml                     # uv project configuration and dependencies
├── uv.lock                            # Dependency lockfile
├── notebooks/
│   └── research/
│       ├── 04_DescriptiveSta.ipynb     # Descriptive statistics and default-rate plots
│       ├── 07_beta_binomial_piloto.ipynb
│       ├── 09_regresion_logistica_piloto.ipynb
│       └── Curado_Data.ipynb          # Data cleaning, target creation and temporal split
├── src/
│   ├── data/                          # Cleaned CSV files (train, test, validation)
│   │   └── scenarios/                 # Generated scenario CSVs + index (gitignored)
│   │       ├── train_holdout/         # Clean 10k holdout controls (false alarms/power)
│   │       └── validation/            # validation_B plus natural drift
│   ├── drift/                         # Drift detection package
│   │   ├── __init__.py                # Package exports
│   │   ├── metrics_computation.py     # PSI, KS, multi-feature summary, comparison helpers
│   │   └── simulate.py                # Controlled drift scenarios + validation A/B split
│   ├── evaluation/                    # Bootstrap, jackknife, detectors, AUC, analysis
│   │   ├── resampling.py              # IID bootstrap intervals, null draws, jackknife
│   │   ├── timeseries.py              # Block bootstrap/jackknife for temporal dependence
│   │   ├── scenarios.py               # In-memory known-shift scenarios
│   │   ├── detectors.py               # Fixed vs empirical alarm rules
│   │   ├── performance.py             # Fixed-model and rolling-origin AUC
│   │   ├── analysis.py                # Train/test/validation inference pipeline
│   │   ├── scenario_pipeline.py       # Scenario detector/AUC study (train holdout + validation)
│   │   ├── probability_shift.py       # Score/probability shift across windows and drift scenarios
│   │   ├── early_warning.py           # Sequential monitor: detection delay, lead time, outcome horizon
│   │   ├── decision.py                # Bayesian decision tree: monitor vs not, expected loss
│   │   ├── run_analysis.py            # Inference CLI entry point
│   │   └── run_scenarios.py           # Scenario-study CLI entry point
│   ├── origination_model_stats/       # Installable package entry point
│   └── training/                      # Maximum-likelihood and Bayesian models
│       ├── beta_binomial.py           # Beta posteriors and posterior comparison
│       └── logistic_regression.py     # MLE logistic regression, Wald tests
├── results/                           # Generated CSVs, plots and findings
└── tests/
    ├── test_drift.py                  # Unit and synthetic data tests for drift metrics
    ├── test_evaluation.py             # Resampling, scenarios, detectors and AUC tests
    ├── test_simulate.py               # Drift simulator and validation split
    ├── test_scenario_pipeline.py      # Thresholds and scenario summaries
    └── test_timeseries.py             # Block bootstrap and delete-a-block jackknife
```

---

## 5. Drift Module Specification (`src/drift/metrics_computation.py`)

All drift functions accept `polars.Series`, `numpy.ndarray`, or a Python
`Sequence` for the elementary statistics, and `polars.DataFrame` for the
multi-feature helpers:

* `compute_psi(reference, target, n_bins=10, epsilon=1e-4, strategy="quantile") -> float`:
  - Quantile-based bin edges computed on `reference`.
  - Edge deduplication for repeated values (e.g., zero-heavy features).
  - Outermost bin edges set to $(-\infty, +\infty)$ to capture out-of-range monitoring values.
  - Epsilon smoothing (`1e-4`) applied to 0-frequency bins before re-normalizing.
* `compute_psi_table(reference, target, n_bins=10, ...) -> pl.DataFrame`:
  - Detailed breakdown with columns: `bin`, `ref_count`, `target_count`, `ref_pct`, `target_pct`, `psi_contribution`.
* `compute_ks(reference, target) -> tuple[float, float]`:
  - Returns `(ks_statistic, p_value)` using two-sample Kolmogorov-Smirnov test.
* `compare_datasets_drift(reference, targets={"test": df_test, "validation": df_val}, columns=[...]) -> pl.DataFrame`:
  - High-level function returning a Polars DataFrame comparing `train` directly to `test` and `validation`.
* `compute_temporal_drift(reference, monitoring, date_col="issue_d", freq="3mo", ...) -> pl.DataFrame`:
  - Partitions monitoring data into temporal chunks (e.g., quarterly) and evaluates drift against `reference`.

---

## 6. Evaluation Pipeline (`src/evaluation/`)

- `resampling.py`: two-sample bootstrap CIs for PSI/KS (`bootstrap_drift_ci`),
  null draws under no drift (`drift_null_distribution`), empirical quantiles,
  and delete-a-group jackknife (`jackknife_psi`, `jackknife_grid`). These
  assume independent observations.
- `timeseries.py`: time-series variants required because loans arrive in
  autocorrelated monthly cohorts. Moving-block and stationary bootstrap over
  time-ordered rows (`block_bootstrap_drift_ci`, `block_null_distribution`) and
  delete-a-block jackknife (`block_jackknife_psi`), following Hyndman &
  Athanasopoulos (FPP3, Section 12.5). Default block length is the median
  monthly cohort size.
- `scenarios.py`: replicated no-change and known-shift scenarios. Continuous
  features use location shifts in reference standard deviations; `term` and
  `emp_length` use category-mass shifts (`kind="category"`).
- `detectors.py`: conventional rules (PSI > 0.25, KS p < 0.05) and empirical
  rules (statistic > feature-specific null q95), plus false-alarm/power tables
  with bootstrap intervals.
- `performance.py`: fixed logistic model trained before 2013, AUC per calendar
  window, and expanding-window rolling-origin AUC.
- `analysis.py` / `run_analysis.py`: runs all stages, writes `results/*.csv`
  and `results/findings.md`. Seeds are fixed; scenario resamples are independent
  from threshold resamples.
- `drift/simulate.py` / `evaluation/scenario_pipeline.py`: controlled scenario
  study. Scenarios come from a clean 10k train holdout (which the base model
  never sees) and from `validation_B`. Null thresholds are bootstrapped on the
  model-training population with a moving-block bootstrap, not on
  `validation_A`: a single month cannot identify temporal dependence. `k=0` on
  the clean holdout measures false alarms; validation results are reported as
  increments over their own `k=0`.

## 6b. Modeling Modules (`src/training/`)

- `logistic_regression.py`: unpenalized logistic regression fitted by maximum
  likelihood with `scipy`. Detects complete/quasi-complete separation,
  computes the information-based covariance, coefficient tables, and
  block Wald tests for comparing windows.
- `beta_binomial.py`: Beta posterior for each cohort's default rate and a
  Monte Carlo comparison of two independent posteriors
  (`P(theta_current > theta_reference)` and the difference in percentage points).
- `evaluation/performance.py`: the fixed design used by the analysis (scaled
  predictors, grouped sparse states, California and 36-month terms as reference
  categories), fixed-model AUC, and expanding-window rolling-origin AUC.
  Also `fit_scoring_model(loans)` which returns the fitted pre-2013 model plus
  the sparse-state grouping used to score cohorts and scenarios.

## 6c. Decision, score-shift and early-warning modules (`src/evaluation/`)

- `probability_shift.py`: scores the fixed model in each window and measures
  how the predicted-probability distribution drifts versus train (score-level
  PSI/KS, mean predicted probability, AUC). Also scores simulated validation
  drift scenarios to show the mechanism (`mean_shift`/`noise` move the score,
  `label_flip` moves only the label).
- `early_warning.py`: a sequential (online) covariate monitor over a ramping
  drift sequence. Reports detection lag, confirmation lag (first material AUC
  drop) and lead time, plus the structural outcome-maturity horizon from the
  `term` column (36/60 months). Cohorts are moving-block resamples matching the
  block-bootstrap null threshold.
- `decision.py`: a Bayesian decision tree over `monitor` vs `not monitor` with
  expected loss. Inputs are the detector's sensitivity and false-alarm rate
  (from the scenario study) and a Bayesian prior `P(drift)` (from the
  Beta-Binomial posterior). Outputs include expected value of monitoring, EVPI,
  efficiency and the breakeven prior.

## 7. Coding & Contribution Rules for Agents

1. **Polars Idioms:** Always prefer Polars native expressions (`df.select(...)`, `df.filter(...)`, `df.with_columns(...)`). Do not convert large DataFrames to Pandas or Python lists.
2. **Type Safety:** Include type annotations for all new functions and public APIs.
3. **No Regressions:** Always verify that `uv run pytest` passes after making code edits.
4. **Reproducibility:** Keep fixed random seeds in tests and experiments. The pipeline defaults to seed `2026`; scenario resamples are independent from threshold resamples.
5. **Generated artifacts:** `src/data/scenarios/` is gitignored. Regenerate it with `uv run python src/evaluation/run_scenarios.py` instead of committing CSVs. `results/` is kept in git as the reproducible output of the analysis.
6. **Roadmap status:** tasks 3, 5, 6, 7, 8, 9, 10, 12, 13 and 14 are implemented, plus
   three closing analyses: the score/probability shift, the sequential early-warning
   monitor, and the Bayesian decision tree (`probability_shift.py`,
   `early_warning.py`, `decision.py`). Remaining work is the written report and
   presentation (tasks 15 to 18).

## 8. Current Results Snapshot

Generated by `run_analysis.py` and `run_scenarios.py` (seed 2026). Update this
section by re-running the pipelines, not by hand.

- Fixed `PSI > 0.25` alerts in 1 of 14 `train` vs `test`/`validation` contrasts;
  empirical q95 null thresholds are below 0.25 for every feature.
- False-alarm rate: fixed PSI 0.000, empirical PSI 0.061. Power at a 0.5 SD
  shift: fixed PSI 0.536, empirical PSI 0.869.
- Fixed-model AUC: train 0.682, test 0.680, validation 0.688.
- Bayesian probability of higher default rate: test 0.413, validation 0.9996.
- Scenarios: `label_flip` lowers AUC without moving PSI, `mean_shift` raises PSI
  with almost no AUC change, and `noise` moves both. Covariate drift detectors
  do not replace performance monitoring.
- Score shift: the fixed model's mean predicted probability moves from 0.1535
  (train) to 0.1718 (test) and 0.1891 (validation), with validation score PSI
  ~0.14; simulated `noise` and `mean_shift` move the score with `k`, while
  `label_flip` does not.
- Early warning: the covariate signal is available at origination and the
  outcome matures over the loan `term` (36 months for ~78% of loans, 60 for the
  rest), so a drift alert structurally precedes performance confirmation. On a
  ramping sequence the monitor detects `mean_shift` at onset (lag ~0) with almost
  no AUC degradation, and `noise` contemporaneously; `label_flip` is invisible.
- Bayesian decision tree: the empirical PSI detector (sensitivity 0.87,
  false-alarm 0.061) makes monitoring worthwhile for any P(drift) above the
  breakeven prior (~0.017), with an expected value of monitoring of ~0.70 `L_deg`
  at the validation posterior (P(drift) ~1.0).
- Full tables and limitations: `results/findings.md` and
  `results/scenario_findings.md`.
