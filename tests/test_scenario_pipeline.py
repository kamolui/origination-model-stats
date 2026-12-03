"""Tests for the scenario study helpers."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from evaluation.scenario_pipeline import (
    split_train_holdout,
    summarize,
    threshold_table,
)


def test_split_train_holdout_is_deterministic_and_disjoint():
    frame = pl.DataFrame({"x": list(range(200))})
    first_model, first_holdout = split_train_holdout(frame, n_holdout=40, seed=7)
    second_model, second_holdout = split_train_holdout(frame, n_holdout=40, seed=7)
    assert first_model.equals(second_model)
    assert first_holdout.equals(second_holdout)
    assert first_holdout.height == 40
    assert set(first_model["x"]).isdisjoint(set(first_holdout["x"]))


def test_threshold_table_has_one_row_per_feature():
    rng = np.random.default_rng(1)
    reference = pl.DataFrame(
        {
            "issue_d": [date(2012, 1 + index % 12, 1) for index in range(500)],
            "x": rng.normal(0, 1, 500),
            "y": rng.normal(5, 2, 500),
        }
    )
    table = threshold_table(
        reference,
        features=["x", "y"],
        target_size=100,
        source="train_holdout",
        n_resamples=20,
        seed=2,
    )
    assert table.height == 2
    assert set(table.columns) >= {"source", "feature", "psi_q95", "ks_q95"}
    assert (table["psi_q95"] >= 0).all()
    assert (table["ks_q95"] >= 0).all()
    assert table["source"].unique().to_list() == ["train_holdout"]


def test_summarize_reports_false_alarms_and_power():
    rows = []
    for source in ("train_holdout",):
        for kind in ("mean_shift",):
            for k in (0.0, 1.0):
                for seed in range(3):
                    detected = k > 0
                    rows.append(
                        {
                            "source": source,
                            "kind": kind,
                            "k": k,
                            "seed": seed,
                            "max_psi": 0.01 if k == 0 else 0.6,
                            "max_ks": 0.01 if k == 0 else 0.4,
                            "auc": 0.70 - 0.05 * k,
                            "default_rate_pct": 15.0,
                            "psi_fixed": detected,
                            "psi_empirical": detected,
                            "ks_fixed": detected,
                            "ks_empirical": detected,
                        }
                    )
    summary = summarize(pl.DataFrame(rows), n_resamples=50, seed=3).sort("k")
    baseline = summary.filter(pl.col("k") == 0).row(0, named=True)
    changed = summary.filter(pl.col("k") == 1).row(0, named=True)
    assert baseline["psi_fixed_rate"] == 0.0
    assert changed["psi_fixed_rate"] == 1.0
    assert changed["mean_delta_psi"] == pytest.approx(0.59)
    assert changed["mean_delta_auc"] == pytest.approx(-0.05)
