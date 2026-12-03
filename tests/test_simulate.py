"""Tests for the controlled drift simulator and the validation A/B split."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from drift.metrics_computation import compute_psi
from drift.simulate import (
    KINDS,
    generate_grid,
    make_scenario,
    split_validation,
)


@pytest.fixture()
def frame() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    size = 200
    return pl.DataFrame(
        {
            "issue_d": [date(2013, 5, 1)] * size,
            "loan_amnt": rng.uniform(1_000, 20_000, size),
            "int_rate": rng.uniform(5, 25, size),
            "annual_inc": rng.uniform(15_000, 120_000, size),
            "dti": rng.uniform(0, 40, size),
            "wide": rng.normal(1_000, 100, size),
            "term": rng.choice([36, 60], size, p=[0.7, 0.3]),
            "emp_length": rng.integers(0, 11, size).astype(float),
            "addr_state_CA": rng.integers(0, 2, size).astype(float),
            "addr_state_TX": rng.integers(0, 2, size).astype(float),
            "loan_status": rng.choice([0, 1], size, p=[0.85, 0.15]),
        }
    )


def test_k_zero_is_an_exact_copy(frame):
    for kind in KINDS:
        result = make_scenario(frame, kind, 0, columns=["int_rate"], seed=1)
        assert result.equals(frame)
        assert result is not frame


def test_mean_shift_moves_mean_and_psi_grows_with_k(frame):
    standard_deviation = float(frame["int_rate"].std())
    shifted = make_scenario(
        frame, "mean_shift", 0.5, columns=["int_rate"], seed=3
    )
    expected = float(frame["int_rate"].mean()) + 0.5 * standard_deviation
    assert float(shifted["int_rate"].mean()) == pytest.approx(expected, rel=1e-6)

    baseline = compute_psi(frame["int_rate"], shifted["int_rate"], n_bins=10)
    larger = make_scenario(frame, "mean_shift", 1.0, columns=["int_rate"], seed=3)
    assert compute_psi(frame["int_rate"], larger["int_rate"], n_bins=10) > baseline


def test_scale_changes_dispersion_and_noise_adds_variance(frame):
    scaled = make_scenario(frame, "scale", 0.5, columns=["wide"], seed=4)
    assert float(scaled["wide"].std()) == pytest.approx(
        1.5 * float(frame["wide"].std()), rel=1e-6
    )
    noisy = make_scenario(frame, "noise", 1.0, columns=["wide"], seed=4)
    assert float(noisy["wide"].std()) > float(frame["wide"].std())


def test_clipping_keeps_valid_ranges(frame):
    tiny = frame.with_columns(
        pl.lit(0.001).alias("int_rate"),
        pl.lit(100.0).alias("annual_inc"),
        pl.lit(100.0).alias("loan_amnt"),
    )
    result = make_scenario(
        tiny,
        "mean_shift",
        2.0,
        columns=["int_rate", "annual_inc", "loan_amnt", "dti"],
        seed=5,
    )
    assert result["int_rate"].min() >= 0.01
    assert result["annual_inc"].min() >= 0.01
    assert result["loan_amnt"].min() >= 0.01
    assert result["dti"].min() >= 0.0


def test_seed_reproducibility(frame):
    first = make_scenario(frame, "noise", 0.5, columns=["dti"], seed=9)
    second = make_scenario(frame, "noise", 0.5, columns=["dti"], seed=9)
    third = make_scenario(frame, "noise", 0.5, columns=["dti"], seed=10)
    assert first.equals(second)
    assert not first.equals(third)


def test_label_flip_raises_default_rate(frame):
    result = make_scenario(frame, "label_flip", 1.0, seed=6)
    base = float(frame["loan_status"].mean())
    assert float(result["loan_status"].mean()) == pytest.approx(2 * base, abs=0.02)
    assert set(result["loan_status"].unique().to_list()).issubset({0, 1})


def test_category_mix_increases_focal_category(frame):
    result = make_scenario(
        frame,
        "category_mix",
        2.0,
        columns=["term", "addr_state_CA"],
        seed=7,
    )
    assert result.height == frame.height
    assert float((result["term"] == 36).mean()) > float((frame["term"] == 36).mean())


def test_split_validation_is_deterministic_and_disjoint():
    frame = pl.DataFrame({"x": list(range(100))})
    first_a, first_b = split_validation(frame, seed=11)
    second_a, second_b = split_validation(frame, seed=11)
    assert first_a.equals(second_a)
    assert first_b.equals(second_b)
    assert first_a.height + first_b.height == frame.height
    assert set(first_a["x"]).isdisjoint(set(first_b["x"]))


def test_generate_grid_writes_reproducible_index(tmp_path, frame):
    first = generate_grid(frame, tmp_path, kinds=["mean_shift"], k_values=[0.0, 1.0], seeds=[0, 1])
    second = generate_grid(frame, tmp_path, kinds=["mean_shift"], k_values=[0.0, 1.0], seeds=[0, 1])
    assert first.equals(second)
    assert first.height == 4
    assert (tmp_path / "scenarios_index.csv").exists()
    assert len(list(tmp_path.glob("mean_shift_*.csv"))) == 4
