"""Tests for the Bayesian retrain-or-keep decision analysis."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from evaluation.decision import (
    RetrainInputs,
    alarm_probability,
    breakeven_prior,
    decision_curve,
    degradation_loss,
    expected_loss_keep,
    expected_loss_retrain,
    expected_saving,
    monitor_cost_sensitivity,
    monitor_evaluation,
    monitor_value,
    portfolio_loss,
    posterior_given_alarm,
    posterior_given_no_alarm,
    recommend_retrain,
    retrain_decision,
)


def _inputs(**kwargs) -> RetrainInputs:
    defaults = dict(
        p_drift=0.5,
        loss_degradation=500_000.0,
        cost_retrain=150_000.0,
        loss_residual=0.0,
    )
    defaults.update(kwargs)
    return RetrainInputs(**defaults)


def test_validation_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        RetrainInputs(p_drift=1.5)
    with pytest.raises(ValueError):
        RetrainInputs(p_drift=0.5, loss_residual=600_000.0)
    with pytest.raises(ValueError):
        RetrainInputs(p_drift=0.5, cost_retrain=-1.0)


def test_keep_loss_is_p_times_degradation():
    assert expected_loss_keep(_inputs(p_drift=0.4, loss_degradation=500_000)) == pytest.approx(200_000)


def test_retrain_loss_is_cost_plus_residual():
    inp = _inputs(p_drift=0.4, cost_retrain=150_000, loss_residual=50_000)
    assert expected_loss_retrain(inp) == pytest.approx(150_000 + 0.4 * 50_000)


def test_recommend_retrain_at_high_posterior():
    assert recommend_retrain(_inputs(p_drift=0.9, loss_degradation=500_000, cost_retrain=150_000))
    assert not recommend_retrain(_inputs(p_drift=0.1, loss_degradation=500_000, cost_retrain=150_000))


def test_breakeven_prior_is_cost_over_preventable_loss():
    # 150k / (500k - 0) = 0.30
    assert breakeven_prior(500_000, 150_000, 0.0) == pytest.approx(0.30)


def test_breakeven_prior_is_infinite_when_residual_equals_degradation():
    assert math.isinf(breakeven_prior(500_000, 150_000, 500_000))


def test_retrain_decision_returns_saving():
    result = retrain_decision(_inputs(p_drift=1.0, loss_degradation=500_000, cost_retrain=150_000))
    assert result["recommend_retrain"] is True
    assert result["expected_saving"] == pytest.approx(350_000)


def test_decision_curve_crosses_at_breakeven():
    curve = decision_curve(loss_degradation=500_000, cost_retrain=150_000, loss_residual=0.0)
    assert curve.height == 101
    # At p=0.3 keep and retrain cost the same: find the row closest to 0.3.
    nearest = curve.with_columns((curve["p_drift"] - 0.30).abs().alias("dist")).sort("dist").row(0, named=True)
    assert nearest["loss_keep"] == pytest.approx(nearest["loss_retrain"], abs=1.0)


def test_posterior_given_alarm_is_bayes_rule():
    # 0.2 * 0.9 / (0.2 * 0.9 + 0.8 * 0.05)
    expected = 0.2 * 0.9 / (0.2 * 0.9 + 0.8 * 0.05)
    assert posterior_given_alarm(0.2, 0.9, 0.05) == pytest.approx(expected)


def test_posteriors_complement_with_alarm():
    # P(drift|alarm) + P(drift|no alarm) over a full prior must be consistent
    # with the total probability of drift (weighted by alarm/no-alarm).
    prior, sen, fpr = 0.3, 0.8, 0.1
    p_alarm = posterior_given_alarm(prior, sen, fpr)
    p_no = posterior_given_no_alarm(prior, sen, fpr)
    alarm = prior * sen + (1 - prior) * fpr
    assert alarm * p_alarm + (1 - alarm) * p_no == pytest.approx(prior)


def test_monitor_value_is_non_negative():
    result = monitor_value(prior=0.5, sensitivity=0.9, false_alarm_rate=0.05)
    assert result["expected_value_monitoring"] >= -1e-9
    assert result["expected_loss_monitor"] <= result["expected_loss_no_monitor"] + 1e-9


def test_degradation_loss_matches_extra_defaults():
    result = degradation_loss(difference_pp=1.0, n_loans=10_000, avg_loan_amount=10_000, lgd_fraction=0.5)
    assert result["extra_defaults"] == pytest.approx(100.0)
    assert result["loss"] == pytest.approx(100.0 * 10_000 * 0.5)


def test_degradation_loss_ignores_negative_difference():
    result = degradation_loss(difference_pp=-0.5, n_loans=10_000, avg_loan_amount=10_000, lgd_fraction=0.5)
    assert result["extra_defaults"] == pytest.approx(0.0)
    assert result["loss"] == pytest.approx(0.0)


def test_portfolio_loss_counts_total_principal():
    frame = pl.DataFrame(
        {
            "loan_amnt": [10_000.0] * 10_000,
            "loan_status": [0] * 10_000,
        }
    )
    result = portfolio_loss(frame, difference_pp=1.0, lgd_fraction=0.5)
    assert result["total_principal"] == pytest.approx(100_000_000.0)
    assert result["n_loans"] == 10_000
    assert result["extra_defaults"] == pytest.approx(100.0)
    # loss = (1/100) * total_principal * lgd
    assert result["loss"] == pytest.approx(0.01 * 100_000_000.0 * 0.5)
    assert result["loss_per_dollar_lent"] == pytest.approx(0.005)


def test_portfolio_loss_clips_negative_difference():
    frame = pl.DataFrame({"loan_amnt": [5_000.0, 5_000.0], "loan_status": [0, 0]})
    result = portfolio_loss(frame, difference_pp=-2.0)
    assert result["extra_defaults"] == pytest.approx(0.0)
    assert result["loss"] == pytest.approx(0.0)


def test_alarm_probability_is_weighted_rule():
    assert alarm_probability(0.3, 0.8, 0.1) == pytest.approx(0.3 * 0.8 + 0.7 * 0.1)


def test_monitor_evaluation_perfect_detector():
    # Perfect detector: monitoring achieves perfect information.
    result = monitor_evaluation(
        prior=0.5,
        sensitivity=1.0,
        false_alarm_rate=0.0,
        loss_degradation=1.0,
        cost_monitor=0.0,
        cost_response=0.3,
        residual_fraction=0.0,
    )
    assert result["expected_loss_not_monitor"] == pytest.approx(0.5)
    assert result["expected_loss_monitor"] == pytest.approx(0.15)
    assert result["expected_loss_perfect"] == pytest.approx(0.15)
    assert result["expected_value_monitoring"] == pytest.approx(0.35)
    assert result["efficiency"] == pytest.approx(1.0)
    assert result["breakeven_prior"] == pytest.approx(0.3)
    assert result["recommend_monitor"] is True


def test_monitor_evaluation_is_never_worse_than_perfect_info_bound():
    result = monitor_evaluation(
        prior=0.4,
        sensitivity=0.8,
        false_alarm_rate=0.1,
        loss_degradation=500_000.0,
        cost_monitor=5_000.0,
        cost_response=150_000.0,
        residual_fraction=0.15,
    )
    # Monitoring can only be as good as perfect information or worse.
    assert result["expected_loss_monitor"] >= result["expected_loss_perfect"] - 1e-9
    if result["expected_loss_monitor"] < result["expected_loss_not_monitor"]:
        assert result["recommend_monitor"] is True


def test_monitor_evaluation_prior_zero_has_no_degradation_loss():
    result = monitor_evaluation(
        prior=0.0,
        sensitivity=0.8,
        false_alarm_rate=0.1,
        loss_degradation=1.0,
        cost_monitor=0.0,
        cost_response=0.3,
    )
    assert result["expected_loss_not_monitor"] == pytest.approx(0.0)
    # Only false-alarm response cost remains.
    assert result["expected_loss_monitor"] == pytest.approx(0.1 * 0.3)


def test_monitor_cost_sensitivity_shape_and_breakeven():
    table = monitor_cost_sensitivity(
        prior=0.5,
        sensitivity=0.9,
        false_alarm_rate=0.05,
        loss_degradation=1.0,
        response_fractions=(0.0, 0.3),
        monitor_fractions=(0.0, 0.01),
        residual_fraction=0.15,
    )
    assert table.height == 4
    row = table.filter(
        (pl.col("response_fraction") == 0.3) & (pl.col("monitor_fraction") == 0.0)
    ).row(0, named=True)
    # breakeven = cost_response / (L * (1 - residual)) = 0.3 / 0.85
    assert row["break_even_prior"] == pytest.approx(0.3 / 0.85)
