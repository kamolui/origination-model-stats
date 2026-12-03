"""Tests for the score-shift (drift moving model probabilities) module."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from evaluation.probability_shift import score_shift, scenario_shift_summary


def test_score_shift_is_small_for_similar_distributions():
    rng = np.random.default_rng(0)
    reference = rng.normal(0.2, 0.05, 2000)
    target = rng.normal(0.2, 0.05, 500)
    result = score_shift(reference, target)
    assert result["score_psi"] == pytest.approx(0.0, abs=0.05)
    assert result["score_ks"] == pytest.approx(0.0, abs=0.1)


def test_score_shift_rises_when_distribution_moves():
    rng = np.random.default_rng(1)
    reference = rng.normal(0.2, 0.05, 2000)
    close = rng.normal(0.2, 0.05, 500)
    shifted = rng.normal(0.35, 0.05, 500)
    assert score_shift(reference, shifted)["score_psi"] > score_shift(reference, close)["score_psi"]


def test_score_shift_reports_ks_statistic_in_unit_interval():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 2000)
    target = rng.normal(1, 1, 500)
    result = score_shift(reference, target)
    assert 0.0 <= result["score_ks"] <= 1.0
    assert 0.0 <= result["score_ks_pvalue"] <= 1.0


def _scenario_frame() -> pl.DataFrame:
    rows = []
    for kind in ("mean_shift", "noise"):
        for k in (0.0, 0.5):
            for seed in range(3):
                rows.append(
                    {
                        "kind": kind,
                        "k": k,
                        "seed": seed,
                        "mean_predicted_pct": 15.0 + (5.0 if k else 0.0),
                        "delta_mean_predicted_pp": 0.0 if k == 0 else 2.0,
                        "score_psi": 0.05 + k,
                        "score_ks": 0.1 + k,
                        "auc": 0.68 - (0.05 if k else 0.0),
                    }
                )
    return pl.DataFrame(rows)


def test_scenario_shift_summary_computes_mean_and_delta_vs_k0():
    summary = scenario_shift_summary(_scenario_frame())
    assert summary.height == 4  # 2 kinds x 2 k
    row = summary.filter((pl.col("kind") == "mean_shift") & (pl.col("k") == 0.5))
    assert row.height == 1
    # mean_predicted_pct goes 15.0 -> 20.0 across k for this fixture.
    assert float(row["mean_delta_mean_pp_vs_k0"][0]) == pytest.approx(5.0)


def test_scenario_shift_summary_sets_k0_delta_to_zero():
    summary = scenario_shift_summary(_scenario_frame())
    row = summary.filter((pl.col("kind") == "noise") & (pl.col("k") == 0.0))
    assert float(row["mean_delta_score_psi_vs_k0"][0]) == pytest.approx(0.0)
