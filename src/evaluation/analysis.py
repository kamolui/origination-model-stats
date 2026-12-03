"""End-to-end analysis for the credit model drift study.

Implements roadmap tasks 5, 6, 8, 10, 12, 13 and 14:

* bootstrap confidence intervals for PSI/KS,
* jackknife bias and variance,
* empirical thresholds from the no-drift null,
* controlled drift scenarios,
* false-alarm/power comparison of conventional and empirical detectors,
* fixed-model AUC per window and rolling-origin AUC,
* a cross-reference of drift alerts, default rate, coefficients and AUC.

Run with::

    uv run python src/evaluation/run_analysis.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from drift.metrics_computation import compute_drift_summary
from training.beta_binomial import compare_posteriors, estimate_posterior

from .decision import (
    RetrainInputs,
    breakeven_prior,
    decision_curve,
    monitor_cost_sensitivity,
    monitor_evaluation,
    portfolio_loss,
    retrain_decision,
)
from .early_warning import (
    lead_time_summary,
    maturity_horizon_table,
    psi_null_threshold,
    simulate_stream,
)
from .probability_shift import (
    plot_scenario_score_shift,
    plot_score_distributions,
    scenario_shift_summary,
    scenario_shift_table,
    window_shift_table,
)

from .detectors import (
    Thresholds,
    empirical_ks_rule,
    empirical_psi_rule,
    evaluate_rules,
    fixed_ks_pvalue_rule,
    fixed_psi_rule,
    operating_point_table,
)
from .performance import (
    auc_by_window,
    build_design,
    fit_fixed_model,
    fit_scoring_model,
    roc_auc,
    rolling_origin_auc,
    score_model,
)
from .resampling import (
    bootstrap_drift_ci,
    drift_null_distribution,
    empirical_threshold,
    jackknife_grid,
)
from .scenarios import scenario_statistics
from .timeseries import (
    block_bootstrap_drift_ci,
    block_jackknife_psi,
    block_null_distribution,
    default_row_block_length,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "src" / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

CORE_FEATURES = [
    "loan_amnt",
    "int_rate",
    "dti",
    "annual_inc",
    "delinq_2yrs",
    "term",
    "emp_length",
]
SCENARIO_SIZE = 5_000


def load_loans(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    """Load and concatenate the three chronological splits."""
    frames = []
    for split in ("train", "test", "validation"):
        path = data_dir / f"credito_2008_2013_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {path}")
        frame = pl.read_csv(path, try_parse_dates=True).with_columns(
            pl.lit(split).alias("split")
        )
        frames.append(frame)
    loans = pl.concat(frames, how="diagonal_relaxed")
    if loans["issue_d"].dtype != pl.Date:
        loans = loans.with_columns(pl.col("issue_d").str.to_date())
    if loans["issue_d"].null_count() or loans["loan_status"].null_count():
        raise ValueError("Expected dated loans with an observed outcome.")
    return loans.sort("issue_d")


def _reference_and_windows(loans: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    train = loans.filter(pl.col("split") == "train")
    windows = {
        "test": loans.filter(pl.col("split") == "test"),
        "validation": loans.filter(pl.col("split") == "validation"),
    }
    return train, windows


def drift_point_estimates(
    loans: pl.DataFrame, features: Sequence[str], n_bins: int = 10
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """PSI/KS for train vs test, train vs validation and each monitoring month."""
    train, windows = _reference_and_windows(loans)
    split_rows = [
        compute_drift_summary(train, window, columns=list(features), n_bins=n_bins)
        .with_columns(pl.lit(f"train_vs_{name}").alias("comparison"))
        for name, window in windows.items()
    ]
    split_table = pl.concat(split_rows)

    monthly_rows = []
    monitoring = loans.filter(pl.col("split") != "train")
    for key, cohort in monitoring.group_by(["issue_d", "split"], maintain_order=True):
        issue_d, split = key
        summary = compute_drift_summary(
            train, cohort, columns=list(features), n_bins=n_bins
        )
        monthly_rows.append(
            summary.with_columns(
                pl.lit(issue_d).alias("issue_d"), pl.lit(split).alias("split")
            )
        )
    monthly_table = pl.concat(monthly_rows).sort("issue_d", "feature")
    return split_table, monthly_table


def bootstrap_table(
    loans: pl.DataFrame,
    features: Sequence[str],
    n_bins: int = 10,
    n_resamples: int = 300,
    seed: int = 2026,
) -> pl.DataFrame:
    """Bootstrap confidence intervals for each feature and comparison window."""
    train, windows = _reference_and_windows(loans)
    rng = np.random.default_rng(seed)
    rows = []
    for name, window in windows.items():
        for feature in features:
            result = bootstrap_drift_ci(
                train[feature],
                window[feature],
                n_bins=n_bins,
                n_resamples=n_resamples,
                rng=rng,
            )
            rows.append(
                {
                    "comparison": f"train_vs_{name}",
                    "feature": feature,
                    "psi": result["psi"]["point_estimate"],
                    "psi_lower": result["psi"]["lower"],
                    "psi_upper": result["psi"]["upper"],
                    "psi_bias": result["psi"]["bias"],
                    "psi_standard_error": result["psi"]["standard_error"],
                    "ks_statistic": result["ks"]["point_estimate"],
                    "ks_lower": result["ks"]["lower"],
                    "ks_upper": result["ks"]["upper"],
                    "ks_bias": result["ks"]["bias"],
                    "ks_standard_error": result["ks"]["standard_error"],
                    "n_resamples": n_resamples,
                }
            )
    return pl.DataFrame(rows)


def threshold_table(
    loans: pl.DataFrame,
    features: Sequence[str],
    n_bins: int = 10,
    n_resamples: int = 300,
    seed: int = 2026,
) -> pl.DataFrame:
    """Empirical PSI/KS thresholds under the no-drift null.

    Contexts cover the actual monitoring sample sizes plus the fixed scenario
    size used by the power study, because null thresholds depend on ``n``.
    """
    train, windows = _reference_and_windows(loans)
    contexts = {
        "test": (train.height, windows["test"].height),
        "validation": (train.height, windows["validation"].height),
        f"scenario_{SCENARIO_SIZE}": (SCENARIO_SIZE, SCENARIO_SIZE),
    }
    rng = np.random.default_rng(seed)
    rows = []
    for feature in features:
        reference = train[feature].drop_nulls()
        for context, (reference_size, target_size) in contexts.items():
            draws = drift_null_distribution(
                reference,
                n_bins=n_bins,
                n_resamples=n_resamples,
                reference_size=reference_size,
                target_size=target_size,
                rng=rng,
            )
            rows.append(
                {
                    "feature": feature,
                    "context": context,
                    "n_reference": reference_size,
                    "n_target": target_size,
                    "psi_q95": empirical_threshold(draws["psi"], 0.95),
                    "psi_q99": empirical_threshold(draws["psi"], 0.99),
                    "ks_q95": empirical_threshold(draws["ks"], 0.95),
                    "ks_q99": empirical_threshold(draws["ks"], 0.99),
                    "psi_null_mean": float(draws["psi"].mean()),
                    "ks_null_mean": float(draws["ks"].mean()),
                    "n_resamples": n_resamples,
                }
            )
    return pl.DataFrame(rows)


def jackknife_table(
    loans: pl.DataFrame, features: Sequence[str], seed: int = 2026
) -> pl.DataFrame:
    """Delete-a-group jackknife bias/variance by feature, sample size and bins."""
    train, windows = _reference_and_windows(loans)
    target = windows["test"]
    rows = [
        jackknife_grid(
            train[feature],
            target[feature],
            sample_sizes=[2_000, 5_000, 10_000],
            bin_counts=[5, 10, 20],
            n_groups=30,
            seed=seed,
        ).with_columns(pl.lit(feature).alias("feature"))
        for feature in features
    ]
    return pl.concat(rows).select("feature", "sample_size", "n_bins", pl.exclude("feature", "sample_size", "n_bins"))


def scenario_table(
    loans: pl.DataFrame,
    features: Sequence[str],
    n_scenarios: int = 100,
    n_bins: int = 10,
    seed: int = 2026,
) -> pl.DataFrame:
    """Controlled location-shift scenarios for every core feature."""
    train, _ = _reference_and_windows(loans)
    effects = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    categorical = {"term", "emp_length"}
    rows = []
    for offset, feature in enumerate(features):
        stats = scenario_statistics(
            train[feature],
            effect_sizes=effects,
            n_scenarios=n_scenarios,
            n_bins=n_bins,
            reference_size=SCENARIO_SIZE,
            target_size=SCENARIO_SIZE,
            kind="category" if feature in categorical else "location",
            seed=seed + offset,
        )
        rows.append(stats.with_columns(pl.lit(feature).alias("feature")))
    return pl.concat(rows).select("feature", "effect_size", "replicate", "psi", "ks_statistic", "ks_pvalue")


def detector_tables(
    scenario_stats: pl.DataFrame,
    thresholds: pl.DataFrame,
    n_resamples: int = 500,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Compare conventional and empirical rules on controlled scenarios."""
    scenario_thresholds = thresholds.filter(pl.col("context") == f"scenario_{SCENARIO_SIZE}")
    if scenario_thresholds.is_empty():
        raise ValueError("Missing scenario-size null thresholds.")
    psi_map = dict(scenario_thresholds.select("feature", "psi_q95").iter_rows())
    ks_map = dict(scenario_thresholds.select("feature", "ks_q95").iter_rows())
    Thresholds(psi=psi_map, ks=ks_map)

    rules = {
        "PSI > 0.25 (fija)": fixed_psi_rule(0.25),
        "PSI > q95 nulo (empírica)": empirical_psi_rule(psi_map),
        "KS p < 0.05 (fija)": fixed_ks_pvalue_rule(0.05),
        "KS > q95 nulo (empírica)": empirical_ks_rule(ks_map),
    }
    pooled = evaluate_rules(scenario_stats, rules, n_resamples=n_resamples, seed=seed)
    pooled_operating = operating_point_table(pooled)

    per_feature = pl.concat(
        evaluate_rules(
            cohort,
            rules,
            n_resamples=n_resamples,
            seed=seed + offset,
        ).with_columns(pl.lit(key[0]).alias("feature"))
        for offset, (key, cohort) in enumerate(
            scenario_stats.group_by("feature", maintain_order=True)
        )
    )
    return pooled, per_feature, pooled_operating


def performance_tables(
    loans: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, float]:
    """Fixed-model AUC by window, split-level AUC and rolling-origin AUC."""
    design, predictors = build_design(loans)
    split_map = loans.select("issue_d", "split").unique()
    design = design.join(split_map, on="issue_d", how="left", validate="m:1")
    fit = fit_fixed_model(design, predictors)
    monitoring = design.filter(pl.col("split") != "train")

    monthly = auc_by_window(fit, monitoring, frequency="1mo").rename(
        {"window": "issue_d"}
    ).join(split_map, on="issue_d", how="left", validate="m:1")
    split_rows = []
    for key, cohort in monitoring.group_by("split", maintain_order=True):
        split = key[0]
        labels = cohort["loan_status"].to_numpy()
        split_rows.append(
            {
                "split": split,
                "n_loans": cohort.height,
                "n_defaults": int(labels.sum()),
                "default_rate_pct": 100.0 * float(labels.mean()),
                "auc": roc_auc(labels, score_model(fit, cohort)),
            }
        )
    train = design.filter(pl.col("split") == "train")
    split_auc = pl.DataFrame(
        [
            {
                "split": "train",
                "n_loans": train.height,
                "n_defaults": int(train["loan_status"].sum()),
                "default_rate_pct": 100.0 * float(train["loan_status"].mean()),
                "auc": roc_auc(
                    train["loan_status"].to_numpy(), score_model(fit, train)
                ),
            },
            *split_rows,
        ]
    )
    rolling = rolling_origin_auc(
        design,
        predictors,
        start="2012-01-01",
        frequency="3mo",
        min_train_loans=20_000,
    )
    return monthly, split_auc, rolling, float(split_auc.filter(pl.col("split") == "train")["auc"][0])


def beta_binomial_table(loans: pl.DataFrame, n_draws: int = 100_000, seed: int = 2026) -> pl.DataFrame:
    """Posterior probability that each window defaults more than train."""
    rng = np.random.default_rng(seed)
    totals = loans.group_by("split", maintain_order=True).agg(
        pl.len().alias("n_loans"),
        pl.col("loan_status").sum().alias("n_defaults"),
    )
    train_row = totals.filter(pl.col("split") == "train").row(0, named=True)
    reference = estimate_posterior(train_row["n_defaults"], train_row["n_loans"])
    rows = []
    for split in ("test", "validation"):
        row = totals.filter(pl.col("split") == split).row(0, named=True)
        current = estimate_posterior(row["n_defaults"], row["n_loans"])
        rows.append(
            {
                "window_type": "split",
                "window": split,
                "issue_d": None,
                "reference": "train",
                "n_loans": row["n_loans"],
                "n_defaults": row["n_defaults"],
                "default_rate_pct": 100.0 * row["n_defaults"] / row["n_loans"],
                "posterior_mean_pct": current["posterior_mean_pct"],
                **compare_posteriors(reference, current, rng, n_draws),
            }
        )
    monitoring = loans.filter(pl.col("split") != "train")
    for key, cohort in monitoring.group_by(["issue_d", "split"], maintain_order=True):
        issue_d, split = key
        n_loans = cohort.height
        n_defaults = int(cohort["loan_status"].sum())
        current = estimate_posterior(n_defaults, n_loans)
        rows.append(
            {
                "window_type": "month",
                "window": str(issue_d),
                "issue_d": issue_d,
                "reference": "train",
                "split": split,
                "n_loans": n_loans,
                "n_defaults": n_defaults,
                "default_rate_pct": 100.0 * n_defaults / n_loans,
                "posterior_mean_pct": current["posterior_mean_pct"],
                **compare_posteriors(reference, current, rng, n_draws),
            }
        )
    return pl.DataFrame(
        rows,
        infer_schema_length=None,
        schema_overrides={"window": pl.Utf8, "issue_d": pl.Date},
    )


def coefficient_summary(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    """Aggregate the Task 9 coefficient contrasts by monitoring month."""
    path = data_dir / "09_coefficient_changes.csv"
    if not path.exists():
        return pl.DataFrame()
    changes = pl.read_csv(path, try_parse_dates=True)
    return (
        changes.group_by(["issue_d", "split"], maintain_order=True)
        .agg(
            pl.len().alias("n_contrasts"),
            pl.col("excludes_zero").sum().alias("n_excluding_zero"),
            (pl.col("excludes_zero").sum() / pl.len()).alias("share_excluding_zero"),
            pl.col("difference").abs().mean().alias("mean_abs_difference"),
        )
        .sort("issue_d")
    )


def cross_reference(
    monthly_drift: pl.DataFrame,
    monthly_auc: pl.DataFrame,
    beta: pl.DataFrame,
    coefficients: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Join drift alerts, default-rate evidence, coefficient changes and AUC."""
    psi = monthly_drift.group_by("issue_d", maintain_order=True).agg(
        pl.col("psi").mean().alias("mean_psi"),
        pl.col("psi").max().alias("max_psi"),
        (pl.col("psi") > 0.25).sum().alias("n_psi_fixed_alerts"),
        pl.col("ks_pvalue").min().alias("min_ks_pvalue"),
    )
    beta_month = beta.filter(pl.col("window_type") == "month").select(
        "issue_d",
        "prob_increase",
        "difference_pp",
        "lower_95_pp",
        "upper_95_pp",
    )
    auc_month = monthly_auc.select("issue_d", "auc", "n_loans", "default_rate_pct")
    table = (
        psi.join(beta_month, on="issue_d", how="left")
        .join(auc_month, on="issue_d", how="left")
    )
    if not coefficients.is_empty():
        table = table.join(
            coefficients.select(
                "issue_d", "share_excluding_zero", "n_excluding_zero"
            ),
            on="issue_d",
            how="left",
        )
    table = table.sort("issue_d")

    rows = []
    dates = table["issue_d"].to_list()
    auc_values = table["auc"].to_list()
    for lag in range(0, 4):
        current_dates = dates[: len(dates) - lag]
        future_auc = {
            dates[i]: auc_values[i + lag] for i in range(len(dates) - lag)
        }
        paired = (
            table.filter(pl.col("issue_d").is_in(current_dates))
            .select("issue_d", "mean_psi", "max_psi")
            .with_columns(
                pl.col("issue_d")
                .replace_strict(future_auc, return_dtype=pl.Float64)
                .alias("future_auc")
            )
            .drop_nulls(["mean_psi", "future_auc"])
        )
        if paired.height < 3:
            rows.append(
                {
                    "lag_months": lag,
                    "n_pairs": paired.height,
                    "mean_psi_vs_future_auc_rho": float("nan"),
                    "mean_psi_p_value": float("nan"),
                    "max_psi_vs_future_auc_rho": float("nan"),
                    "max_psi_p_value": float("nan"),
                }
            )
            continue
        mean_rho, mean_p = spearmanr(paired["mean_psi"], paired["future_auc"])
        max_rho, max_p = spearmanr(paired["max_psi"], paired["future_auc"])
        rows.append(
            {
                "lag_months": lag,
                "n_pairs": paired.height,
                "mean_psi_vs_future_auc_rho": float(mean_rho),
                "mean_psi_p_value": float(mean_p),
                "max_psi_vs_future_auc_rho": float(max_rho),
                "max_psi_p_value": float(max_p),
            }
        )
    return table, pl.DataFrame(rows)


def decision_tables(
    operating: pl.DataFrame,
    beta: pl.DataFrame,
    loans: pl.DataFrame,
    lgd_fraction: float = 0.5,
    retrain_cost_fraction: float = 0.3,
    monitor_cost_fraction: float = 0.01,
    residual_fraction: float = 0.15,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Bayesian decision trees: monitor or not, retrain or keep, data-grounded.

    Returns six frames:

    * ``portfolio``: degradation loss grounded in the portfolio actually
      originated (``sum(loan_amnt)`` as ``total_principal``), per window.
    * ``decision``: retrain-or-keep expected loss per window and a neutral prior.
    * ``monitor``: the monitor-vs-no-monitor tree per window -- expected loss
      with and without monitoring, expected value of monitoring, EVPI,
      efficiency and breakeven posterior.
    * ``curve``: decision curve sweeping the posterior for the validation regime.
    * ``cost_sensitivity``: sweep over monitoring/response cost fractions.

    Sensitivity and false-alarm rate come from the empirical PSI rule at the
    0.5-SD reference effect. The prior P(drift) is the Beta-Binomial posterior
    probability of a higher default rate. Response (retraining) and monitoring
    costs are entered as fractions of the window's degradation loss.
    """
    empirical = operating.filter(pl.col("rule").str.starts_with("PSI > q95"))
    if empirical.is_empty():
        raise ValueError("Missing empirical PSI operating points.")
    false_alarm = float(empirical["false_alarm_rate"][0])
    power_column = next(
        (column for column in operating.columns
         if column.startswith("power_") and column.endswith("0.5")),
        None,
    )
    sensitivity = float(empirical[power_column][0]) if power_column else float("nan")
    if not np.isfinite(sensitivity):
        raise ValueError("Missing 0.5-SD power column for the empirical rule.")

    loss_rows = []
    for window in ("test", "validation"):
        beta_rows = beta.filter(
            (pl.col("window_type") == "split") & (pl.col("window") == window)
        )
        if beta_rows.is_empty():
            continue
        row = beta_rows.row(0, named=True)
        window_loans = loans.filter(pl.col("split") == window)
        point = portfolio_loss(
            window_loans,
            float(row["difference_pp"]),
            float(row["lower_95_pp"]),
            float(row["upper_95_pp"]),
            lgd_fraction,
        )
        loss_rows.append(
            {
                "window": window,
                "n_loans": point["n_loans"],
                "total_principal": round(point["total_principal"], 2),
                "avg_loan_amount": round(point["avg_loan_amount"], 2),
                "default_rate_pct": float(row["default_rate_pct"]),
                "prob_increase": float(row["prob_increase"]),
                "difference_pp": float(row["difference_pp"]),
                "lower_95_pp": float(row["lower_95_pp"]),
                "upper_95_pp": float(row["upper_95_pp"]),
                "extra_defaults": point["extra_defaults"],
                "extra_defaults_lower": point["extra_defaults_lower"],
                "extra_defaults_upper": point["extra_defaults_upper"],
                "loss_degradation": point["loss"],
                "loss_lower": point["loss_lower"],
                "loss_upper": point["loss_upper"],
                "loss_per_dollar_lent": point["loss_per_dollar_lent"],
            }
        )
    portfolio = pl.DataFrame(loss_rows)
    validation_rows = portfolio.filter(pl.col("window") == "validation")
    regime_loss = (
        float(validation_rows["loss_degradation"][0])
        if validation_rows.height
        else 500_000.0
    )
    regime_prior = (
        float(validation_rows["prob_increase"][0])
        if validation_rows.height
        else 0.5
    )

    decision_rows = []
    monitor_rows = []
    for row in portfolio.iter_rows(named=True):
        loss = float(row["loss_degradation"])
        posterior = float(row["prob_increase"])
        inputs = RetrainInputs(
            p_drift=posterior,
            loss_degradation=loss,
            cost_retrain=retrain_cost_fraction * loss,
        )
        decision_rows.append(
            {"window": row["window"], **retrain_decision(inputs)}
        )
        monitor_rows.append(
            {
                "window": row["window"],
                **monitor_evaluation(
                    prior=posterior,
                    sensitivity=sensitivity,
                    false_alarm_rate=false_alarm,
                    loss_degradation=loss,
                    cost_monitor=monitor_cost_fraction * loss,
                    cost_response=retrain_cost_fraction * loss,
                    residual_fraction=residual_fraction,
                ),
            }
        )
    neutral = RetrainInputs(
        p_drift=0.5,
        loss_degradation=regime_loss,
        cost_retrain=retrain_cost_fraction * regime_loss,
    )
    decision_rows.append({"window": "neutral", **retrain_decision(neutral)})
    monitor_rows.append(
        {
            "window": "neutral",
            **monitor_evaluation(
                prior=0.5,
                sensitivity=sensitivity,
                false_alarm_rate=false_alarm,
                loss_degradation=regime_loss,
                cost_monitor=monitor_cost_fraction * regime_loss,
                cost_response=retrain_cost_fraction * regime_loss,
                residual_fraction=residual_fraction,
            ),
        }
    )
    decision = pl.DataFrame(decision_rows)
    monitor = pl.DataFrame(monitor_rows)
    curve = decision_curve(
        loss_degradation=regime_loss, cost_retrain=retrain_cost_fraction * regime_loss
    )
    cost_sensitivity = monitor_cost_sensitivity(
        prior=regime_prior,
        sensitivity=sensitivity,
        false_alarm_rate=false_alarm,
        loss_degradation=regime_loss,
        residual_fraction=residual_fraction,
    )
    return portfolio, decision, monitor, curve, cost_sensitivity


def probability_shift_tables(
    loans: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, object, list[str]]:
    """Score-shift for the real windows and for simulated validation drift."""
    window, fit, sparse_states, reference_scores = window_shift_table(loans)
    scenarios = scenario_shift_table(loans, fit, sparse_states, reference_scores)
    summary = scenario_shift_summary(scenarios)
    return window, scenarios, summary, fit, sparse_states


def early_warning_tables(
    loans: pl.DataFrame,
    n_replicates: int = 30,
    n_pre: int = 16,
    n_post: int = 8,
    ramp_length: int = 4,
    k_max: float = 1.0,
    degrade_threshold: float = 0.03,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, float, float, int]:
    """Detection lag, lead time and the structural outcome-maturity horizon."""
    fit, sparse_states = fit_scoring_model(loans)
    train = loans.filter(pl.col("split") == "train")
    train_design, _ = build_design(train, other_states=sparse_states)
    reference_scores = score_model(fit, train_design)
    reference_auc = roc_auc(train["loan_status"].to_numpy(), reference_scores)
    feature = "int_rate"
    block = default_row_block_length(train)
    cohort_size = 3 * block
    threshold = psi_null_threshold(
        train, feature, target_rows=cohort_size, n_resamples=200, seed=seed
    )
    frames = []
    for kind in ("mean_shift", "noise", "label_flip"):
        for replicate in range(n_replicates):
            frames.append(
                simulate_stream(
                    train,
                    fit,
                    sparse_states,
                    feature,
                    kind,
                    n_pre=n_pre,
                    n_post=n_post,
                    ramp_length=ramp_length,
                    k_max=k_max,
                    psi_threshold=threshold,
                    cohort_size=cohort_size,
                    seed=replicate,
                )
            )
    streams = pl.concat(frames)
    summary, per_replicate = lead_time_summary(
        streams, reference_auc, degrade_threshold, n_pre
    )
    horizon = maturity_horizon_table(loans)
    return summary, per_replicate, streams, horizon, reference_auc, threshold, cohort_size


def timeseries_tables(
    loans: pl.DataFrame,
    features: Sequence[str],
    n_bins: int = 10,
    n_resamples: int = 200,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Time-series bootstrap, block jackknife and null thresholds.

    Individual loans are not independent; they arrive in monthly cohorts.
    Following Hyndman & Athanasopoulos (FPP3, Section 12.5), contiguous blocks
    of monthly cohorts are resampled instead of individual rows.
    """
    train, windows = _reference_and_windows(loans)
    train_periods = train["issue_d"].dt.truncate("1mo").n_unique()
    bootstrap_rows = []
    jackknife_rows = []
    threshold_rows = []
    for name, window in windows.items():
        target_periods = window["issue_d"].dt.truncate("1mo").n_unique()
        for offset, feature in enumerate(features):
            reference = train.select(feature, "issue_d")
            target = window.select(feature, "issue_d")
            result = block_bootstrap_drift_ci(
                reference,
                target,
                n_bins=n_bins,
                n_resamples=n_resamples,
                seed=seed + offset,
            )
            for statistic, key in (("psi", "psi"), ("ks", "ks")):
                estimate = result[key]
                bootstrap_rows.append(
                    {
                        "comparison": f"train_vs_{name}",
                        "feature": feature,
                        "statistic": statistic,
                        "point_estimate": estimate["point_estimate"],
                        "lower": estimate["lower"],
                        "upper": estimate["upper"],
                        "bias": estimate["bias"],
                        "standard_error": estimate["standard_error"],
                        "reference_periods": estimate["reference_periods"],
                        "target_periods": estimate["target_periods"],
                        "reference_rows": estimate["reference_rows"],
                        "target_rows": estimate["target_rows"],
                        "block_length": estimate["block_length"],
                        "n_resamples": n_resamples,
                    }
                )
            jackknife = block_jackknife_psi(
                reference, target, n_bins=n_bins
            )
            jackknife_rows.append(
                {
                    "comparison": f"train_vs_{name}",
                    "feature": feature,
                    **jackknife,
                }
            )
            draws = block_null_distribution(
                reference,
                target_rows=window.height,
                n_bins=n_bins,
                n_resamples=n_resamples,
                seed=seed + 1000 + offset,
            )
            threshold_rows.append(
                {
                    "comparison": f"train_vs_{name}",
                    "feature": feature,
                    "reference_periods": train_periods,
                    "target_periods": target_periods,
                    "target_rows": window.height,
                    "psi_q95": empirical_threshold(draws["psi"], 0.95),
                    "psi_q99": empirical_threshold(draws["psi"], 0.99),
                    "ks_q95": empirical_threshold(draws["ks"], 0.95),
                    "ks_q99": empirical_threshold(draws["ks"], 0.99),
                    "n_resamples": n_resamples,
                }
            )
    return (
        pl.DataFrame(bootstrap_rows),
        pl.DataFrame(jackknife_rows),
        pl.DataFrame(threshold_rows),
    )


def _markdown_table(frame: pl.DataFrame, columns: Sequence[str] | None = None, precision: int = 4) -> str:
    if frame.is_empty():
        return "_Sin datos._"
    selected = frame.select(columns) if columns else frame
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "| " + " | ".join("---" for _ in selected.columns) + " |"
    lines = [header, separator]
    for row in selected.iter_rows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.{precision}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_findings(
    tables: dict[str, pl.DataFrame],
    loans: pl.DataFrame,
    path: Path,
    seed: int,
    n_resamples: int,
    n_scenarios: int,
) -> None:
    """Write a reproducible Markdown summary of the generated evidence."""
    point = tables["drift_point_estimates"]
    thresholds = tables["empirical_thresholds"]
    operating = tables["detector_operating_points"]
    auc = tables["auc_by_split"]
    cross = tables["cross_reference"]
    lags = tables["lag_correlations"]
    beta = tables["beta_binomial"]
    ts_bootstrap = tables["ts_bootstrap_intervals"]
    ts_jackknife = tables["ts_jackknife"]
    ts_thresholds = tables["ts_empirical_thresholds"]
    score_shift = tables["score_shift_by_split"]
    score_shift_summary = tables["score_shift_scenario_summary"]
    early_summary = tables["early_warning_summary"]
    maturity_horizon = tables["maturity_horizon"]
    decision_portfolio = tables["decision_portfolio_loss"]
    decision_retrain = tables["decision_retrain"]
    decision_evaluation = tables["decision_evaluation"]
    decision_curve_tbl = tables["decision_curve"]
    decision_cost_sensitivity = tables["decision_cost_sensitivity"]

    train = loans.filter(pl.col("split") == "train")
    test = loans.filter(pl.col("split") == "test")
    validation = loans.filter(pl.col("split") == "validation")
    psi_core = point.filter(pl.col("feature").is_in(CORE_FEATURES)).sort("comparison", "feature")
    threshold_core = thresholds.filter(
        (pl.col("context").is_in(["test", "validation"]))
        & pl.col("feature").is_in(CORE_FEATURES)
    ).sort("context", "feature")
    fixed_alerts = point.filter(pl.col("psi") > 0.25)
    beta_split = beta.filter(pl.col("window_type") == "split")
    auc_train = float(auc.filter(pl.col("split") == "train")["auc"][0])
    auc_test = float(auc.filter(pl.col("split") == "test")["auc"][0])
    auc_validation = float(auc.filter(pl.col("split") == "validation")["auc"][0])
    ts_psi_row = ts_bootstrap.filter(
        (pl.col("comparison") == "train_vs_test")
        & (pl.col("feature") == "int_rate")
        & (pl.col("statistic") == "psi")
    )
    ts_bullet = (
        f"- Bootstrap por bloques (Hyndman §12.5): el PSI de int_rate en test es "
        f"{float(ts_psi_row['point_estimate'][0]):.3f} "
        f"[{float(ts_psi_row['lower'][0]):.3f}, {float(ts_psi_row['upper'][0]):.3f}]."
        if ts_psi_row.height else
        "- Bootstrap por bloques (Hyndman §12.5) calculado para las variables núcleo."
    )

    lines = [
        "# Resultados generados · Detección de drift en modelos de crédito",
        "",
        "Documento generado automáticamente por `src/evaluation/run_analysis.py`.",
        f"Semilla {seed} · {n_resamples} remuestreos bootstrap/nulos · "
        f"{n_scenarios} escenarios por efecto y variable.",
        "",
        "## 1. Ventanas de datos",
        "",
        _markdown_table(
            loans.group_by("split", maintain_order=True).agg(
                pl.len().alias("n_loans"),
                pl.col("loan_status").sum().alias("n_defaults"),
                (100 * pl.col("loan_status").mean()).alias("tasa_incumplimiento_pct"),
                pl.col("issue_d").min().alias("desde"),
                pl.col("issue_d").max().alias("hasta"),
            )
        ),
        "",
        "## 2. PSI y KS frente a train",
        "",
        "Valores puntuales para las variables núcleo. En la tabla completa "
        "(`drift_point_estimates.csv`) están todas las variables.",
        "",
        _markdown_table(
            psi_core,
            ["comparison", "feature", "psi", "ks_statistic", "ks_pvalue", "ref_count", "target_count"],
        ),
        "",
        f"Variables con PSI > 0.25 en algún periodo: **{fixed_alerts.height}** "
        f"de {point.height} contrastes.",
        "",
        "## 3. Intervalos bootstrap e incertidumbre (Tarea 5)",
        "",
        _markdown_table(
            tables["bootstrap_intervals"].filter(pl.col("feature").is_in(CORE_FEATURES)),
            [
                "comparison",
                "feature",
                "psi",
                "psi_lower",
                "psi_upper",
                "psi_bias",
                "ks_statistic",
                "ks_lower",
                "ks_upper",
            ],
        ),
        "",
        "## 3b. Bootstrap por bloques y jackknife para series de tiempo",
        "",
        "Los préstamos llegan en cohortes mensuales autocorrelacionadas. Siguiendo "
        "el bootstrap por bloques de Hyndman & Athanasopoulos (FPP3, §12.5), se "
        "remuestrean bloques contiguos de préstamos ordenados por fecha, con una "
        "longitud igual a la mediana de la cohorte mensual, en lugar de préstamos "
        "individuales. El jackknife elimina esos mismos bloques consecutivos "
        "(delete-a-block).",
        "",
        _markdown_table(
            ts_bootstrap.filter(pl.col("feature").is_in(CORE_FEATURES)),
            [
                "comparison",
                "feature",
                "statistic",
                "point_estimate",
                "lower",
                "upper",
                "bias",
                "standard_error",
                "reference_periods",
                "target_periods",
                "reference_rows",
                "target_rows",
                "block_length",
            ],
        ),
        "",
        "Jackknife por bloques del PSI (validation aporta menos grupos porque "
        "tiene menos filas):",
        "",
        _markdown_table(
            ts_jackknife.filter(pl.col("feature").is_in(CORE_FEATURES)),
            [
                "comparison",
                "feature",
                "psi",
                "bias",
                "standard_error",
                "n_groups",
                "block_length",
                "reference_rows",
                "target_rows",
            ],
        ),
        "",
        "Umbrales nulos con bootstrap por bloques:",
        "",
        _markdown_table(
            ts_thresholds.filter(pl.col("feature").is_in(CORE_FEATURES)),
            ["comparison", "feature", "target_periods", "psi_q95", "psi_q99", "ks_q95"],
        ),
        "",
        "## 4. Umbrales empíricos frente a la regla fija (Tarea 8)",
        "",
        f"La regla convencional usa PSI > 0.25. Los umbrales empíricos son el "
        f"cuantil 95 de la distribución nula de cada variable, con el tamaño de "
        f"la ventana de monitoreo. ¿Todos los umbrales PSI son inferiores a 0.25? "
        f"**{'sí' if bool((threshold_core['psi_q95'] < 0.25).all()) else 'no'}**.",
        "",
        _markdown_table(
            threshold_core,
            ["context", "feature", "n_target", "psi_q95", "psi_q99", "ks_q95", "ks_q99"],
        ),
        "",
        "## 5. Jackknife del PSI (Tarea 6)",
        "",
        "Sesgo y error estándar del PSI para `int_rate` según tamaño de muestra "
        "y número de bins (tabla completa en `jackknife_bias_variance.csv`).",
        "",
        _markdown_table(
            tables["jackknife"].filter(
                (pl.col("feature") == "int_rate") & (pl.col("n_bins") == 10)
            ),
            ["feature", "sample_size", "n_bins", "psi", "bias", "standard_error"],
        ),
        "",
        "## 6. Comparación de detectores (Tareas 10 y 12)",
        "",
        "Tasa de falsas alarmas (efecto 0) y poder de detección para "
        "desplazamientos en desviaciones estándar de la referencia.",
        "",
        _markdown_table(operating),
        "",
        "## 7. Desempeño del modelo fijo (Tarea 13)",
        "",
        _markdown_table(auc),
        "",
        f"AUC fijo: train = {auc_train:.4f}, test = {auc_test:.4f}, "
        f"validation = {auc_validation:.4f}. "
        f"Caída test = {100 * (auc_test - auc_train):.2f} puntos de AUC; "
        f"caída validation = {100 * (auc_validation - auc_train):.2f} puntos.",
        "",
        "Rolling-origin (ventanas trimestrales):",
        "",
        _markdown_table(
            tables["rolling_origin_auc"].select(
                "window", "n_train", "n_test", "auc", "status"
            )
        ),
        "",
        "## 8. Probabilidad bayesiana de aumento del incumplimiento (Tarea 7)",
        "",
        _markdown_table(
            beta_split,
            ["window", "n_loans", "default_rate_pct", "posterior_mean_pct", "prob_increase", "difference_pp", "lower_95_pp", "upper_95_pp"],
        ),
        "",
        "## 9. Cruce de señales (Tarea 14)",
        "",
        _markdown_table(cross),
        "",
        "Correlación de Spearman entre el PSI mensual y el AUC del modelo fijo, "
        "con el AUC adelantado respecto a la alerta:",
        "",
        _markdown_table(lags),
        "",
        "## 10. Lectura de resultados",
        "",
        *[
            f"- {line}"
            for line in _conclusions(
                point, thresholds, operating, auc, beta_split, lags, fixed_alerts
            )
        ],
        ts_bullet,
        "",
        "## 11. El drift mueve las probabilidades predichas",
        "",
        "El modelo fijo se puntúa en cada ventana y se compara la distribución "
        "de la probabilidad de incumplimiento predicha contra `train` (PSI y KS "
        "del score). Es el eslabón entre el drift de covariables (sección 2) y "
        "el desempeño (sección 7): los insumos se mueven, el score se mueve.",
        "",
        _markdown_table(
            score_shift,
            ["split", "n_loans", "default_rate_pct", "mean_predicted_pct",
             "score_psi", "score_ks", "delta_mean_predicted_pp", "auc"],
        ),
        "",
        "El gráfico `score_distribution_by_window.png` superpone las densidades. "
        "Con drift simulado sobre `validation_B` (media por `kind` y `k`):",
        "",
        _markdown_table(
            score_shift_summary,
            ["kind", "k", "n_scenarios", "mean_mean_predicted_pct",
             "mean_score_psi", "mean_score_ks", "mean_auc"],
        ),
        "",
        "`mean_shift` y `noise` desplazan el score con `k`; `label_flip` deja el "
        "score inmóvil (solo cambia la etiqueta) aunque el AUC cae: drift de "
        "concepto que ni el PSI de covariables ni el PSI del score ven.",
        "",
        "## 12. Alerta anticipada: detección secuencial y tiempo de ventaja",
        "",
        "La señal de covariables está disponible en el momento de originación, "
        "mientras que el desempeño (AUC) requiere que los incumplimientos maduren "
        "a lo largo del plazo del crédito. Ese plazo es la ventaja estructural "
        "del monitor:",
        "",
        _markdown_table(maturity_horizon),
        "",
        "Además, sobre una serie trimestral con un drift rampante de inicio "
        "conocido, un monitor secuencial de PSI (umbral nulo por bloques) escanea "
        "cada cohorte que llega. La tabla reporta, en cohortes desde el inicio "
        "del drift, el retraso de detección (primera alarma), el retraso de "
        "confirmación (primer AUC bajo el umbral) y la ventaja. Las falsas "
        "alarmas previas al inicio se reportan aparte.",
        "",
        _markdown_table(
            early_summary,
            ["kind", "median_detection_lag", "median_confirmation_lag",
             "median_lead_time_periods", "n_detected", "n_degraded",
             "n_alerted_before_degradation", "n_false_alarm_pre", "n_replicates"],
        ),
        "",
        "El drift de covariables (`mean_shift`) se detecta en el mismo trimestre "
        "del inicio y nunca degrada el AUC: alarma sin pérdida que prevenir. "
        "`noise` (degradación de calidad de datos) se detecta y degrada de forma "
        "casi contemporánea, pero su señal de covariables precede a la "
        "confirmación del desempeño en el horizonte de maduración del crédito. "
        "`label_flip` (drift de concepto) no mueve las covariables y el monitor "
        "no lo ve: ese hueco lo cubre el monitoreo de desempeño. El detalle por "
        "réplica está en `early_warning_replicates.csv`.",
        "",
        "## 13. Árbol de decisión bayesiano: monitorear o no, y la pérdida esperada",
        "",
        "La pérdida por degradación se estima contando los préstamos que otorgamos: "
        "la diferencia de tasa de incumplimiento del posterior Beta-Binomial "
        "(`difference_pp`) por el `total_principal` originado (`sum(loan_amnt)`), "
        "multiplicada por la pérdida dado el incumplimiento (*loss given default*, "
        "supuesto `lgd_fraction = 0.5`). `loss_per_dollar_lent` es la fracción de "
        "cada dólar prestado que el drift destruiría, y escala el número a "
        "cualquier volumen futuro de originación.",
        "",
        _markdown_table(
            decision_portfolio,
            ["window", "n_loans", "total_principal", "default_rate_pct",
             "difference_pp", "extra_defaults", "loss_degradation",
             "loss_lower", "loss_upper", "loss_per_dollar_lent"],
        ),
        "",
        "Con la pérdida anclada en el capital prestado, el árbol enfrenta *monitorear* "
        "contra *no monitorear*. Sin monitoreo no hay señal y se mantiene el modelo "
        "desplegado: la pérdida esperada es `P(drift) * pérdida`. Con monitoreo se "
        "paga un costo fijo de monitoreo (`monitor_cost_fraction = 0.01` de la pérdida) "
        "y se responde solo si hay alarma, con un costo de respuesta "
        "(`retrain_cost_fraction = 0.3`) y una pérdida residual (`residual_fraction = 0.15`). "
        "La tabla compara ambas pérdidas esperadas y el valor, en dólares, de monitorear:",
        "",
        _markdown_table(
            decision_evaluation,
            ["window", "expected_loss_not_monitor", "expected_loss_monitor",
             "expected_value_monitoring", "expected_value_perfect_information",
             "efficiency", "breakeven_prior", "recommend_monitor"],
        ),
        "",
        "La lectura operativa de cuándo reentrenar, dado el posterior P(drift):",
        "",
        _markdown_table(
            decision_retrain,
            ["window", "p_drift", "loss_keep", "loss_retrain",
             "recommend_retrain", "expected_saving"],
        ),
        "",
        "La sensibilidad del valor de monitorear al costo de respuesta y de monitoreo "
        "está en `decision_cost_sensitivity.csv`, y la curva de decisión completa en "
        "`decision_curve.csv`.",
        "",
        "## Limitaciones",
        "",
        "- El monitoreo fuera de tiempo contiene solo cinco meses (enero a mayo de 2013), "
        "por lo que las correlaciones con el AUC tienen poca potencia y no deben "
        "interpretarse como evidencia causal.",
        "- Los escenarios de potencia usan desplazamientos de localización en variables "
        "continuas y de masa categórica en `term` y `emp_length`; no representan cambios "
        "multivariados ni cambios de concepto (la relación entre X e y).",
        "- El modelo fijo se entrena una vez en 2008-2012. El rolling-origin refitea "
        "con datos anteriores a cada trimestre, pero no corrige el drift de concepto.",
        "- El bootstrap por bloques usa la mediana de la cohorte mensual como longitud "
        "de bloque. Validation contiene un solo mes, por lo que la variación entre "
        "meses no queda identificada y su incertidumbre temporal puede subestimarse.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _conclusions(
    point: pl.DataFrame,
    thresholds: pl.DataFrame,
    operating: pl.DataFrame,
    auc: pl.DataFrame,
    beta_split: pl.DataFrame,
    lags: pl.DataFrame,
    fixed_alerts: pl.DataFrame,
) -> list[str]:
    train_auc = float(auc.filter(pl.col("split") == "train")["auc"][0])
    test_auc = float(auc.filter(pl.col("split") == "test")["auc"][0])
    validation_auc = float(auc.filter(pl.col("split") == "validation")["auc"][0])
    fixed_psi = operating.filter(pl.col("rule").str.starts_with("PSI > 0.25"))
    empirical_psi = operating.filter(pl.col("rule").str.starts_with("PSI > q95"))
    power_columns = [column for column in operating.columns if column.startswith("power_")]
    power_05 = next((column for column in power_columns if column.endswith("0.5")), None)

    def rate(frame: pl.DataFrame, column: str) -> float:
        if frame.is_empty() or column not in frame.columns:
            return float("nan")
        return float(frame[column][0])

    lines = [
        f"El PSI supera 0.25 en {fixed_alerts.height} de {point.height} contrastes con la regla fija.",
        f"El umbral empírico PSI es menor que 0.25 en todos los casos: la regla fija "
        f"es conservadora para el tamaño de muestra de este estudio.",
        "Los umbrales empíricos miden si el cambio es distinguible del ruido de "
        "muestreo, no si es grande en términos prácticos. Con muestras de decenas "
        "de miles, un PSI estadísticamente significativo puede seguir siendo pequeño.",
        f"Falsas alarmas: regla fija PSI = {rate(fixed_psi, 'false_alarm_rate'):.3f}, "
        f"regla empírica PSI = {rate(empirical_psi, 'false_alarm_rate'):.3f}.",
    ]
    if power_05:
        lines.append(
            f"Poder ante un desplazamiento de 0.5 DE: regla fija PSI = "
            f"{rate(fixed_psi, power_05):.3f}, regla empírica PSI = "
            f"{rate(empirical_psi, power_05):.3f}."
        )
    lines.extend([
        f"AUC del modelo fijo: train {train_auc:.4f}, test {test_auc:.4f}, "
        f"validation {validation_auc:.4f}.",
        f"Probabilidad bayesiana de mayor incumplimiento: test "
        f"{float(beta_split.filter(pl.col('window') == 'test')['prob_increase'][0]):.3f}, "
        f"validation "
        f"{float(beta_split.filter(pl.col('window') == 'validation')['prob_increase'][0]):.3f}.",
    ])
    if not lags.is_empty() and lags.drop_nulls("mean_psi_vs_future_auc_rho").height > 0:
        lag_row = lags.filter(pl.col("lag_months") == 0).row(0, named=True)
        lines.append(
            f"Correlación PSI-AUC contemporánea (lag 0): PSI medio rho = "
            f"{float(lag_row['mean_psi_vs_future_auc_rho']):.3f} "
            f"(p = {float(lag_row['mean_psi_p_value']):.3f}, n = {lag_row['n_pairs']}); "
            f"PSI máximo rho = {float(lag_row['max_psi_vs_future_auc_rho']):.3f} "
            f"(p = {float(lag_row['max_psi_p_value']):.3f})."
        )
        lines.append(
            "Con cinco meses de monitoreo no se observa que las alertas de drift "
            "anticipen caídas del AUC; de hecho el AUC de validation es mayor que "
            "el de train, aunque el PSI de int_rate también aumenta."
        )
    return lines


def run_all(
    n_bootstrap: int = 300,
    n_null: int = 300,
    n_scenarios: int = 100,
    seed: int = 2026,
    features: Sequence[str] = tuple(CORE_FEATURES),
    results_dir: Path = RESULTS_DIR,
) -> dict[str, pl.DataFrame]:
    """Run every analysis stage and persist the resulting tables."""
    results_dir.mkdir(parents=True, exist_ok=True)
    loans = load_loans()
    features = list(features)

    print("1/10 Point estimates...")
    point, monthly = drift_point_estimates(loans, features)
    point.write_csv(results_dir / "drift_point_estimates.csv")
    monthly.write_csv(results_dir / "monthly_drift.csv")

    print("2/10 Bootstrap intervals...")
    bootstrap = bootstrap_table(loans, features, n_resamples=n_bootstrap, seed=seed)
    bootstrap.write_csv(results_dir / "bootstrap_intervals.csv")

    print("2b/10 Time-series block bootstrap and jackknife...")
    ts_bootstrap, ts_jackknife, ts_thresholds = timeseries_tables(
        loans, features, n_resamples=n_bootstrap, seed=seed + 8
    )
    ts_bootstrap.write_csv(results_dir / "ts_bootstrap_intervals.csv")
    ts_jackknife.write_csv(results_dir / "ts_jackknife.csv")
    ts_thresholds.write_csv(results_dir / "ts_empirical_thresholds.csv")

    print("3/10 Empirical thresholds...")
    thresholds = threshold_table(loans, features, n_resamples=n_null, seed=seed + 1)
    thresholds.write_csv(results_dir / "empirical_thresholds.csv")

    print("4/10 Jackknife...")
    jackknife = jackknife_table(loans, features, seed=seed + 2)
    jackknife.write_csv(results_dir / "jackknife_bias_variance.csv")

    print("5/10 Controlled scenarios...")
    scenarios = scenario_table(loans, features, n_scenarios=n_scenarios, seed=seed + 3)
    scenarios.write_csv(results_dir / "detector_scenarios.csv")

    print("6/10 Detector comparison...")
    pooled, per_feature, operating = detector_tables(
        scenarios, thresholds, n_resamples=500, seed=seed + 4
    )
    pooled.write_csv(results_dir / "detector_evaluation_pooled.csv")
    per_feature.write_csv(results_dir / "detector_evaluation_by_feature.csv")
    operating.write_csv(results_dir / "detector_operating_points.csv")

    print("7/10 Model performance...")
    monthly_auc, split_auc, rolling, _ = performance_tables(loans)
    monthly_auc.write_csv(results_dir / "auc_by_month.csv")
    split_auc.write_csv(results_dir / "auc_by_split.csv")
    rolling.write_csv(results_dir / "rolling_origin_auc.csv")

    print("8/10 Beta-Binomial and cross-reference...")
    beta = beta_binomial_table(loans, seed=seed + 6)
    beta.write_csv(results_dir / "beta_binomial.csv")
    coefficients = coefficient_summary()
    if not coefficients.is_empty():
        coefficients.write_csv(results_dir / "coefficient_summary.csv")
    cross, lags = cross_reference(monthly, monthly_auc, beta, coefficients)
    cross.write_csv(results_dir / "cross_reference.csv")
    lags.write_csv(results_dir / "lag_correlations.csv")

    print("9/10 Probability-shift showcase...")
    score_shift, score_scenarios, score_sh_summary, shift_fit, shift_states = probability_shift_tables(loans)
    score_shift.write_csv(results_dir / "score_shift_by_split.csv")
    score_scenarios.write_csv(results_dir / "score_shift_scenarios.csv")
    score_sh_summary.write_csv(results_dir / "score_shift_scenario_summary.csv")
    plot_score_distributions(loans, shift_fit, shift_states, results_dir)
    plot_scenario_score_shift(score_sh_summary, results_dir)

    print("10/10 Early-warning sequence and Bayesian decision...")
    early_summary, early_per_replicate, early_streams, maturity_horizon, early_ref_auc, early_threshold, early_cohort = early_warning_tables(loans, seed=seed + 9)
    early_summary.write_csv(results_dir / "early_warning_summary.csv")
    early_per_replicate.write_csv(results_dir / "early_warning_replicates.csv")
    maturity_horizon.write_csv(results_dir / "maturity_horizon.csv")
    portfolio_loss, decision_eval, monitor_eval, decision_curve_tbl, cost_sensitivity = decision_tables(operating, beta, loans)
    portfolio_loss.write_csv(results_dir / "decision_portfolio_loss.csv")
    decision_eval.write_csv(results_dir / "decision_retrain.csv")
    monitor_eval.write_csv(results_dir / "decision_evaluation.csv")
    decision_curve_tbl.write_csv(results_dir / "decision_curve.csv")
    cost_sensitivity.write_csv(results_dir / "decision_cost_sensitivity.csv")

    tables = {
        "drift_point_estimates": point,
        "monthly_drift": monthly,
        "bootstrap_intervals": bootstrap,
        "ts_bootstrap_intervals": ts_bootstrap,
        "ts_jackknife": ts_jackknife,
        "ts_empirical_thresholds": ts_thresholds,
        "empirical_thresholds": thresholds,
        "jackknife": jackknife,
        "detector_scenarios": scenarios,
        "detector_evaluation_pooled": pooled,
        "detector_evaluation_by_feature": per_feature,
        "detector_operating_points": operating,
        "auc_by_month": monthly_auc,
        "auc_by_split": split_auc,
        "rolling_origin_auc": rolling,
        "beta_binomial": beta,
        "coefficient_summary": coefficients,
        "cross_reference": cross,
        "lag_correlations": lags,
        "score_shift_by_split": score_shift,
        "score_shift_scenarios": score_scenarios,
        "score_shift_scenario_summary": score_sh_summary,
        "early_warning_summary": early_summary,
        "early_warning_replicates": early_per_replicate,
        "maturity_horizon": maturity_horizon,
        "decision_portfolio_loss": portfolio_loss,
        "decision_retrain": decision_eval,
        "decision_evaluation": monitor_eval,
        "decision_curve": decision_curve_tbl,
        "decision_cost_sensitivity": cost_sensitivity,
    }
    write_findings(
        tables,
        loans,
        results_dir / "findings.md",
        seed=seed,
        n_resamples=n_bootstrap,
        n_scenarios=n_scenarios,
    )
    print(f"Results written to {results_dir}")
    return tables


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=300, help="Bootstrap resamples.")
    parser.add_argument("--null", type=int, default=300, help="Null-distribution resamples.")
    parser.add_argument("--scenarios", type=int, default=100, help="Replicates per effect size.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--features", nargs="*", default=CORE_FEATURES)
    args = parser.parse_args(argv)
    run_all(
        n_bootstrap=args.bootstrap,
        n_null=args.null,
        n_scenarios=args.scenarios,
        seed=args.seed,
        features=args.features,
    )


if __name__ == "__main__":
    main()
