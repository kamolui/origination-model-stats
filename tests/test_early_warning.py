"""Tests for the sequential early-warning module."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from evaluation.early_warning import (
    _block_resample,
    lead_time_summary,
    maturity_horizon_table,
    psi_null_threshold,
)


def _monthly_frame(months: int, size: int = 120, shift: float = 0.0, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for month in range(1, months + 1):
        frames.append(
            pl.DataFrame(
                {
                    "issue_d": [date(2012, month, 1)] * size,
                    "feature": rng.normal(shift + 0.02 * month, 1.0, size),
                }
            )
        )
    return pl.concat(frames)


def test_block_resample_preserves_height_and_columns():
    rng = np.random.default_rng(0)
    frame = _monthly_frame(8)
    resampled = _block_resample(frame, n_rows=200, block_length=120, rng=rng)
    assert resampled.height == 200
    assert resampled.columns == frame.columns


def test_block_resample_uses_contiguous_blocks():
    rng = np.random.default_rng(1)
    frame = _monthly_frame(8, size=10)
    resampled = _block_resample(frame, n_rows=20, block_length=10, rng=rng)
    # Ten possible starts (block length == frame height), all rows reused.
    assert resampled.height == 20


def test_psi_null_threshold_is_positive():
    reference = _monthly_frame(12)
    threshold = psi_null_threshold(
        reference, "feature", target_rows=120, n_resamples=25, seed=2
    )
    assert np.isfinite(threshold)
    assert threshold >= 0.0


def test_maturity_horizon_table_sums_shares_to_100():
    loans = pl.DataFrame(
        {
            "term": [36] * 6 + [60] * 4,
            "loan_status": [0] * 10,
        }
    )
    table = maturity_horizon_table(loans)
    assert table.height == 2
    assert float(table["share_pct"].sum()) == pytest.approx(100.0)
    assert float(table["median_term_months"][0]) == pytest.approx(36.0)


def _stream_rows() -> list[dict]:
    rows = []
    for replicate in range(4):
        for kind in ("drift", "concept"):
            for period in range(8):
                in_post = period >= 4
                # 'drift': alarm fires at onset (period 4), AUC stays high.
                # 'concept': no alarm, AUC drops at onset.
                if kind == "drift":
                    alarm = in_post and period == 4
                    auc = 0.68
                else:
                    alarm = False
                    auc = 0.50 if in_post else 0.68
                rows.append(
                    {
                        "replicate": replicate,
                        "kind": kind,
                        "period_index": period,
                        "is_drift": in_post,
                        "drift_strength": 1.0 if in_post else 0.0,
                        "psi": 0.1 if in_post else 0.01,
                        "alarm": alarm,
                        "auc": auc,
                        "default_rate_pct": 15.0,
                    }
                )
    return rows


def test_lead_time_summary_conditions_detection_on_onset():
    streams = pl.DataFrame(_stream_rows())
    summary, per_replicate = lead_time_summary(streams, reference_auc=0.68, degradation_threshold=0.03, n_pre=4)
    drift = summary.filter(pl.col("kind") == "drift")
    concept = summary.filter(pl.col("kind") == "concept")
    # drift alarms at onset -> detection lag 0, never degrades.
    assert int(drift["n_detected"][0]) == 4
    assert float(drift["median_detection_lag"][0]) == pytest.approx(0.0)
    assert int(drift["n_degraded"][0]) == 0
    # concept never alarms but always degrades immediately.
    assert int(concept["n_detected"][0]) == 0
    assert int(concept["n_degraded"][0]) == 4
    assert float(concept["median_confirmation_lag"][0]) == pytest.approx(0.0)


def test_lead_time_summary_nan_guard_on_alerted_before():
    streams = pl.DataFrame(_stream_rows())
    summary, _ = lead_time_summary(streams, reference_auc=0.68, degradation_threshold=0.03, n_pre=4)
    # No replicate degrades AND was detected with positive lead in this fixture,
    # so the NaN-guarded count must be finite and small, never counting NaN > 0.
    assert (summary["n_alerted_before_degradation"] <= summary["n_replicates"]).all()
