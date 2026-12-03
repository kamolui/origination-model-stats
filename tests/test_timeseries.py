"""Tests for time-series block bootstrap and delete-a-block jackknife."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from evaluation.timeseries import (
    block_bootstrap_drift_ci,
    block_jackknife_psi,
    block_null_distribution,
    default_block_length,
    default_row_block_length,
    time_blocks,
)


def _monthly_frame(months: int, size: int = 120, shift: float = 0.0, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for month in range(1, months + 1):
        frames.append(
            pl.DataFrame(
                {
                    "issue_d": [date(2012, month, 1)] * size,
                    "feature": rng.normal(shift + 0.05 * month, 1.0, size),
                }
            )
        )
    return pl.concat(frames)


def test_time_blocks_groups_months_in_order():
    frame = _monthly_frame(6)
    blocks = time_blocks(frame)
    assert len(blocks) == 6
    assert all(block.height == 120 for block in blocks)
    assert [block["issue_d"][0] for block in blocks] == [
        date(2012, month, 1) for month in range(1, 7)
    ]


def test_default_block_length_is_bounded():
    assert default_block_length(1) == 1
    assert default_block_length(4) == 2
    assert default_block_length(55) == 4
    assert default_block_length(1000) == 10


def test_default_row_block_length_is_one_month():
    frame = _monthly_frame(6)
    assert default_row_block_length(frame) == 120


def test_block_bootstrap_drift_ci_returns_intervals():
    reference = _monthly_frame(12, shift=0.0, seed=1)
    target = _monthly_frame(6, shift=0.5, seed=2)
    result = block_bootstrap_drift_ci(
        reference,
        target,
        n_bins=10,
        n_resamples=40,
        block_length=3,
        seed=3,
    )
    for key in ("psi", "ks"):
        estimate = result[key]
        assert estimate["lower"] <= estimate["point_estimate"] <= estimate["upper"]
        assert estimate["standard_error"] >= 0
        assert estimate["reference_periods"] == 12
        assert estimate["target_periods"] == 6
        assert estimate["block_length"] == 3


def test_stationary_bootstrap_runs():
    reference = _monthly_frame(12, seed=4)
    target = _monthly_frame(6, seed=5)
    result = block_bootstrap_drift_ci(
        reference,
        target,
        n_resamples=25,
        block_length=3,
        stationary=True,
        seed=6,
    )
    assert np.isfinite(result["psi"]["point_estimate"])
    assert np.isfinite(result["psi"]["lower"])


def test_block_null_distribution_shapes():
    reference = _monthly_frame(12, seed=7)
    draws = block_null_distribution(
        reference,
        target_rows=360,
        n_resamples=30,
        block_length=120,
        seed=8,
    )
    assert draws["psi"].shape == (30,)
    assert draws["ks"].shape == (30,)
    assert np.isfinite(draws["psi"]).all()


def test_block_jackknife_returns_variance():
    reference = _monthly_frame(12, shift=0.0, seed=9)
    target = _monthly_frame(6, shift=0.4, seed=10)
    result = block_jackknife_psi(
        reference, target, n_bins=10, block_length=120
    )
    assert result["n_groups"] == 6
    assert result["variance"] >= 0
    assert result["standard_error"] == pytest.approx(np.sqrt(result["variance"]))
    assert np.isfinite(result["bias"])


def test_block_jackknife_requires_multiple_target_blocks():
    reference = _monthly_frame(12, seed=11)
    target = _monthly_frame(1, seed=12)
    result = block_jackknife_psi(reference, target, block_length=120)
    assert result["n_groups"] < 2
    assert np.isnan(result["variance"])


def test_block_resampling_requires_one_feature():
    reference = _monthly_frame(6).with_columns(
        pl.Series("another", np.arange(720))
    )
    with pytest.raises(ValueError, match="exactly one feature"):
        block_bootstrap_drift_ci(reference, reference, n_resamples=5, seed=1)
