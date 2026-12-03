"""Tests for bootstrap, jackknife, scenarios, detectors and AUC utilities."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from evaluation.analysis import cross_reference
from evaluation.detectors import (
    bootstrap_proportion_ci,
    empirical_psi_rule,
    evaluate_rules,
    fixed_ks_pvalue_rule,
    fixed_psi_rule,
    operating_point_table,
)
from evaluation.performance import roc_auc, rolling_origin_auc
from evaluation.resampling import (
    bootstrap_ci,
    bootstrap_drift_ci,
    drift_null_distribution,
    empirical_threshold,
    jackknife_grid,
    jackknife_psi,
)
from evaluation.scenarios import scenario_statistics, shift_sample


def test_bootstrap_ci_bounds_and_bias():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 1_000)
    target = rng.normal(0.5, 1, 1_000)
    result = bootstrap_ci(
        reference,
        target,
        statistic=lambda a, b: float(a.mean() - b.mean()),
        n_resamples=100,
        seed=7,
    )
    assert result["lower"] < result["point_estimate"] < result["upper"]
    assert result["standard_error"] > 0
    assert np.isfinite(result["bias"])


def test_bootstrap_drift_ci_contains_psi_and_ks():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 800)
    target = rng.normal(1.0, 1.2, 800)
    result = bootstrap_drift_ci(reference, target, n_bins=8, n_resamples=60, seed=3)
    for key in ("psi", "ks"):
        assert result[key]["lower"] <= result[key]["point_estimate"] <= result[key]["upper"]
        assert result[key]["standard_error"] >= 0


def test_null_threshold_exceeds_typical_null_value():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 2_000)
    draws = drift_null_distribution(reference, n_resamples=80, seed=4)
    threshold = empirical_threshold(draws["psi"], 0.95)
    assert threshold > np.median(draws["psi"])
    assert threshold == pytest.approx(np.quantile(draws["psi"], 0.95))


def test_jackknife_returns_nonnegative_variance():
    rng = np.random.default_rng(3)
    reference = rng.normal(0, 1, 1_000)
    target = rng.normal(0.4, 1, 1_000)
    result = jackknife_psi(reference, target, n_bins=10, n_groups=20, seed=5)
    assert result["variance"] >= 0
    assert result["standard_error"] == pytest.approx(np.sqrt(result["variance"]))
    assert np.isfinite(result["bias"])


def test_jackknife_grid_shape():
    rng = np.random.default_rng(6)
    frame = jackknife_grid(
        rng.normal(0, 1, 1_000),
        rng.normal(0.3, 1, 1_000),
        sample_sizes=[300, 600],
        bin_counts=[5, 10],
        n_groups=15,
        seed=8,
    )
    assert frame.height == 4
    assert set(frame.columns) >= {"sample_size", "n_bins", "bias", "variance"}


def test_shift_sample_moves_mean_in_standard_deviation_units():
    reference = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    shifted = shift_sample(reference, n_samples=5_000, effect_size=1.0, rng=np.random.default_rng(9))
    assert shifted.mean() == pytest.approx(reference.mean() + reference.std(ddof=1), abs=0.15)


def test_category_shift_moves_mass_to_high_category():
    reference = np.array([36.0] * 700 + [60.0] * 300)
    shifted = shift_sample(
        reference, n_samples=5_000, effect_size=1.0, rng=np.random.default_rng(9), kind="category"
    )
    assert (shifted == 60.0).mean() > (reference == 60.0).mean() + 0.1
    assert shift_sample(
        reference, n_samples=1_000, effect_size=0.0, rng=np.random.default_rng(9), kind="category"
    ).tolist() == np.random.default_rng(9).choice(reference, size=1_000, replace=True).tolist()


def test_scenario_statistics_increase_with_effect():
    rng = np.random.default_rng(10)
    reference = rng.normal(0, 1, 2_000)
    stats = scenario_statistics(
        reference,
        effect_sizes=[0.0, 1.0],
        n_scenarios=15,
        reference_size=600,
        target_size=600,
        seed=11,
    )
    none = stats.filter(pl.col("effect_size") == 0.0)["psi"].mean()
    large = stats.filter(pl.col("effect_size") == 1.0)["psi"].mean()
    assert large > none > 0


def test_fixed_and_empirical_rules():
    stats = pl.DataFrame(
        {
            "feature": ["x", "x", "y", "y"],
            "effect_size": [0.0, 1.0, 0.0, 1.0],
            "psi": [0.05, 0.40, 0.20, 0.30],
            "ks_statistic": [0.02, 0.30, 0.10, 0.20],
            "ks_pvalue": [0.9, 1e-6, 0.2, 0.01],
        }
    )
    assert fixed_psi_rule(0.25)(stats).tolist() == [False, True, False, True]
    assert fixed_ks_pvalue_rule(0.05)(stats).tolist() == [False, True, False, True]
    empirical = empirical_psi_rule({"x": 0.10, "y": 0.15})
    assert empirical(stats).tolist() == [False, True, True, True]


def test_evaluate_rules_and_operating_points():
    rng = np.random.default_rng(12)
    rows = []
    for effect in (0.0, 1.0):
        for _ in range(40):
            psi = rng.uniform(0.0, 0.1) if effect == 0 else rng.uniform(0.3, 0.5)
            rows.append(
                {
                    "feature": "x",
                    "effect_size": effect,
                    "psi": psi,
                    "ks_statistic": psi,
                    "ks_pvalue": 0.5 if effect == 0 else 1e-5,
                }
            )
    stats = pl.DataFrame(rows)
    rules = {
        "fixed": fixed_psi_rule(0.25),
        "ks": fixed_ks_pvalue_rule(0.05),
    }
    evaluation = evaluate_rules(stats, rules, n_resamples=100, seed=13)
    assert evaluation.height == 4
    operating = operating_point_table(evaluation)
    fixed_row = operating.filter(pl.col("rule") == "fixed")
    assert float(fixed_row["false_alarm_rate"][0]) == 0.0
    assert float(fixed_row["power_1.0"][0]) == 1.0


def test_bootstrap_proportion_ci():
    rate, lower, upper = bootstrap_proportion_ci([True] * 80 + [False] * 20, n_resamples=200, seed=14)
    assert rate == pytest.approx(0.8)
    assert lower <= rate <= upper


def test_roc_auc_perfect_reversed_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert np.isnan(roc_auc([1, 1], [0.2, 0.3]))


def test_rolling_origin_auc_respects_time_order():
    rng = np.random.default_rng(15)
    dates = [date(2012, month, 1) for month in (1, 4, 7, 10)]
    frames = []
    for issue_date in dates:
        x = rng.normal(0, 1, 400)
        probability = 1 / (1 + np.exp(-(-0.2 + 1.2 * x)))
        y = rng.binomial(1, probability)
        frames.append(
            pl.DataFrame(
                {
                    "issue_d": [issue_date] * 400,
                    "loan_status": y,
                    "intercept": np.ones(400),
                    "x": x,
                }
            )
        )
    design = pl.concat(frames)
    result = rolling_origin_auc(
        design,
        ["intercept", "x"],
        start="2012-04-01",
        frequency="3mo",
        min_train_loans=100,
    )
    assert result.height >= 3
    assert result.filter(pl.col("status") == "ok").height >= 1
    assert result["auc"].drop_nulls().is_between(0, 1).all()


def test_cross_reference_lag_alignment():
    dates = [date(2013, month, 1) for month in range(1, 6)]
    drift = pl.DataFrame(
        {
            "issue_d": dates,
            "feature": ["x"] * 5,
            "psi": [0.01, 0.02, 0.03, 0.04, 0.05],
            "ks_pvalue": [0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )
    auc = pl.DataFrame(
        {
            "issue_d": dates,
            "auc": [0.70, 0.69, 0.68, 0.67, 0.66],
            "n_loans": [100] * 5,
            "default_rate_pct": [15.0] * 5,
        }
    )
    beta = pl.DataFrame(
        {
            "window_type": ["month"] * 5,
            "window": [str(item) for item in dates],
            "issue_d": dates,
            "prob_increase": [0.5, 0.6, 0.7, 0.8, 0.9],
            "difference_pp": [0.1] * 5,
            "lower_95_pp": [-0.1] * 5,
            "upper_95_pp": [0.2] * 5,
        },
        schema_overrides={"issue_d": pl.Date},
    )
    coefficients = pl.DataFrame(
        {
            "issue_d": dates,
            "share_excluding_zero": [0.1] * 5,
            "n_excluding_zero": [1] * 5,
        }
    )
    table, lags = cross_reference(drift, auc, beta, coefficients)
    assert table.height == 5
    assert lags.height == 4
    assert lags["n_pairs"].to_list() == [5, 4, 3, 2]
