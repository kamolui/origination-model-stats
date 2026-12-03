# Plan: origination-model-stats - drift simulation and remaining tasks

## Context

`origination-model-stats` is the Lending Club credit-drift final project (due Dec 4). Done so far: PSI/KS module (`src/drift/metrics_computation.py`), Beta-Binomial (`src/training/beta_binomial.py`), logistic MLE (`src/training/logistic_regression.py`), notebooks 04/07/09.

Problem: the real data is too clean. Train vs test/validation shows only mild natural drift (e.g. `int_rate` PSI 0.265 vs train), so we cannot measure detector power or check whether drift predicts AUC loss. Fix: build a simulated drift dataset from `credito_2008_2013_validation.csv` with known, controlled perturbations (this is readme task 10, which unlocks tasks 8, 12, 14).

You said you will apply the plan yourself, so nothing is edited in the repo.

## 1. Drift simulator: `src/drift/simulate.py` (new, ~80 lines, numpy + polars only)

One function, `make_scenario(df, kind, k, columns, seed) -> pl.DataFrame`. Perturbations scale with each column's own std so one `k` means the same thing for every feature.

| kind | Operation | Models |
|---|---|---|
| `mean_shift` | `x + k * std(x)` | covariate drift (e.g. rising rates) |
| `scale` | `mean + (x - mean) * (1 + k)` | variance change |
| `noise` | `x + N(0, (k * std)^2)` | data-quality degradation |
| `category_mix` | resample rows with weights tilted toward a few `addr_state_*` / `term` values, strength `k` | population mix change |
| `label_flip` | raise default rate by `k * base_rate` (flip a random share of 0 to 1) | prior / concept drift, needed so AUC can actually fall |

Rules:
- Clip to valid ranges after perturbing (`int_rate > 0`, `annual_inc > 0`, `loan_amnt > 0`, `dti >= 0`). Keep `term` and `emp_length` discrete (round), and keep one-hot columns 0/1.
- Seeded `numpy.random.default_rng(seed)`. Never mutate the input.
- Grid: `k in {0, 0.1, 0.25, 0.5, 1, 2}`, 3 or more seeds per cell. `k=0` is the no-drift control for the false-alarm rate.
- Perturb a numeric feature subset by default (`loan_amnt, int_rate, annual_inc, dti`), and add a "single feature" vs "all features" switch.

## 2. Keep scenarios separate from the null bootstrap

Task 5 bootstraps the null on validation, and task 10 says scenarios must be separate from the threshold resamples. So split validation once with a fixed seed:
- `validation_A` (50%): null bootstrap for PSI/KS thresholds (tasks 5, 8).
- `validation_B` (50%): the only source for simulated scenarios (task 10).

Reference for PSI/KS stays `train`, per the agreed comparison rule.

Open caveat to decide: validation already drifts from train (PSI 0.265 on `int_rate`), so `k=0` will not read 0. Report the **increment over the `k=0` scenario**, not the absolute PSI. Optional cleaner control: repeat the same grid on a random 10k holdout of train. I recommend including it, it is cheap.

## 3. Output

`src/data/scenarios/{kind}_k{k}_s{seed}.csv` plus one `scenarios_index.csv` (kind, k, seed, columns, n_rows, base_default_rate, new_default_rate). Gitignore the generated CSVs if the total size is large and keep the generator reproducible instead (`uv run python -m drift.simulate`).

## 4. Use the scenarios downstream

- **Task 12 (detectors):** for each scenario compute PSI and KS vs train, and flag with (a) fixed PSI > 0.25 and (b) the empirical threshold (95th percentile of the `validation_A` null). Output: false-alarm rate (from `k=0`) and power by `kind` and `k`, with bootstrap CIs.
- **Task 13/14 (AUC link):** fit the base logistic on train once (`fit_logistic`), score each scenario and compute AUC. Add `roc_auc(y, score)` via rank statistic (no sklearn, matches the repo's numpy/polars style). Plot AUC drop vs PSI and vs KS. Expect `label_flip` and `mean_shift` on high-coefficient features to move AUC, and `noise` to move PSI more than AUC. That gap is a finding.
- Reuse `compare_datasets_drift` and `compute_drift_summary` unchanged.

## 5. Tests: `tests/test_simulate.py` (one file, small)

- `k=0` returns identical data.
- Mean shift moves the column mean by about `k * std` (tolerance), and PSI is monotone non-decreasing in `k`.
- Clipping holds (no negative `int_rate` or `annual_inc`).
- Same seed gives the same output, different seed gives a different output.
- Label flip raises the default rate by about `k * base`.

## 6. Housekeeping found during exploration

- `notebooks/research/04_DescriptiveSta.ipynb` has unresolved merge markers (`<<<<<<< Updated upstream` near line 142), so it is invalid JSON. Resolve it.
- `pyproject.toml` points at `README.md` (file is `readme.md`) and has a script entry `origination_model_stats:main` that does not exist. Fix or remove.
- `AGENTS.md` mentions `src/testing/` which does not exist.
- `__pycache__` is committed. Add to `.gitignore` and untrack.
- Empty stubs `src/training/fetch_date.py` and `train_model.py`: put the AUC and base-model code in `train_model.py` or delete the stubs.

## 7. Readme updates

Add a short "Simulación de drift" section to `readme.md` (Spanish, like the rest) covering the perturbation table and the A/B validation split. Mark task 10 progress. Remaining tasks without code: 5 bootstrap, 6 jackknife, 8 thresholds, 12 comparison, 13 AUC.

## Order of work

1. Housekeeping fixes (section 6).
2. `simulate.py` and its tests (sections 1, 5).
3. Validation A/B split and scenario generation (sections 2, 3).
4. AUC helper and base model (section 4).
5. Tasks 5, 8, 12, 14 on top of the scenarios.
6. Readme update (section 7).

## Verification

- `uv run pytest` passes, including the new tests.
- `uv run python -m drift.simulate` regenerates `src/data/scenarios/` deterministically (diff two runs).
- Sanity table: PSI and KS vs train by `kind` and `k` rise monotonically with `k`, and the `k=0` row shows the baseline drift.
- AUC by scenario drops for `label_flip`, and the AUC-vs-PSI plot shows the expected relationship.


## Addendum: time-series resampling (Hyndman FPP3 §12.5)

- [x] `src/evaluation/timeseries.py`: moving-block and stationary bootstrap over
  time-ordered loan rows, block null distributions, and delete-a-block jackknife.
- [x] Default block length = median monthly cohort (runs of ~1,119 loans).
- [x] `run_analysis.py` now writes `ts_bootstrap_intervals.csv`, `ts_jackknife.csv`
  and `ts_empirical_thresholds.csv`.
- [x] Scenario thresholds switched from iid to block bootstrap on the training
  population, because `validation_A` is a single month and cannot identify
  temporal dependence.
- [x] Tests in `tests/test_timeseries.py`; full suite passes.
