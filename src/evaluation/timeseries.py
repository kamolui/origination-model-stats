"""Time-series aware bootstrap and jackknife for drift statistics.

Loan-level observations are not independent: they arrive in monthly cohorts
whose distributions are autocorrelated. Resampling individual loans (the iid
bootstrap) breaks that dependence. Following the blocked bootstrap in
Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed.,
Section 12.5), this module resamples contiguous blocks of time-ordered loans.

The default block length is the median monthly cohort size, so a block covers
roughly one month of originations. Two bootstrap variants are provided:

* moving-block bootstrap (fixed block length);
* stationary bootstrap (geometric block lengths, Politis & Romano).

The delete-a-block jackknife removes consecutive blocks of loans to estimate
the bias and variance of PSI while preserving within-block dependence.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil

import numpy as np
import polars as pl

from drift.metrics_computation import compute_ks, compute_psi


def time_blocks(
    frame: pl.DataFrame,
    date_col: str = "issue_d",
    freq: str = "1mo",
) -> list[pl.DataFrame]:
    """Split a time-ordered frame into contiguous calendar-period cohorts."""
    if frame.is_empty():
        raise ValueError("Expected a non-empty frame.")
    if date_col not in frame.columns:
        raise ValueError(f"Missing date column: {date_col}")
    dated = frame
    if frame[date_col].dtype != pl.Date:
        dated = frame.with_columns(pl.col(date_col).str.to_date())
    dated = dated.with_columns(
        pl.col(date_col).dt.truncate(freq).alias("_period")
    )
    periods = dated["_period"].unique().sort()
    return [
        dated.filter(pl.col("_period") == period).drop("_period")
        for period in periods
    ]


def default_block_length(n_periods: int) -> int:
    """Heuristic block length in periods, following the ``n**(1/3)`` rule."""
    if n_periods < 1:
        raise ValueError("Expected at least one period.")
    return max(1, min(n_periods, int(round(n_periods ** (1.0 / 3.0)))))


def default_row_block_length(
    frame: pl.DataFrame, date_col: str = "issue_d"
) -> int:
    """Block length in rows equal to the median monthly cohort size."""
    if frame.is_empty():
        raise ValueError("Expected a non-empty frame.")
    if date_col not in frame.columns:
        raise ValueError(f"Missing date column: {date_col}")
    dated = frame
    if frame[date_col].dtype != pl.Date:
        dated = frame.with_columns(pl.col(date_col).str.to_date())
    counts = (
        dated.group_by(pl.col(date_col).dt.truncate("1mo"))
        .len()["len"]
    )
    return max(1, int(counts.median()))


def _order(frame: pl.DataFrame, date_col: str) -> pl.DataFrame:
    if date_col not in frame.columns:
        raise ValueError(f"Missing date column: {date_col}")
    return frame.sort(date_col, maintain_order=True)


def _single_series(frame: pl.DataFrame, date_col: str) -> pl.Series:
    """Return the single non-date feature column as a Series."""
    values = frame.select(pl.exclude(date_col))
    if values.width != 1:
        raise ValueError(
            "Time-series resampling expects exactly one feature column "
            f"besides {date_col!r}; got {values.width}."
        )
    return values.to_series(0)


def _check_rng(
    rng: np.random.Generator | None, seed: int | None
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Pass either rng or seed, not both.")
    return rng if rng is not None else np.random.default_rng(seed)


def _resample_rows(
    frame: pl.DataFrame,
    block_length: int,
    n_rows: int,
    rng: np.random.Generator,
    stationary: bool = False,
) -> pl.DataFrame:
    """Moving-block or stationary bootstrap over time-ordered rows."""
    count = frame.height
    length = max(1, min(int(block_length), count))
    if stationary:
        indices: list[int] = []
        while len(indices) < n_rows:
            start = int(rng.integers(0, count))
            size = int(rng.geometric(1.0 / length))
            indices.extend(((start + np.arange(size)) % count).tolist())
        selected = np.asarray(indices[:n_rows])
    else:
        n_blocks = int(ceil(n_rows / length))
        starts = rng.integers(0, count - length + 1, size=n_blocks)
        selected = np.concatenate(
            [np.arange(int(start), int(start) + length) for start in starts]
        )[:n_rows]
    return frame[selected]


def block_bootstrap_drift_ci(
    reference: pl.DataFrame,
    target: pl.DataFrame,
    n_bins: int = 10,
    n_resamples: int = 500,
    confidence: float = 0.95,
    block_length: int | None = None,
    stationary: bool = False,
    date_col: str = "issue_d",
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, dict[str, float]]:
    """Block-bootstrap intervals for PSI and KS using the same resamples.

    Both frames are sorted by date. Contiguous blocks of loans are resampled
    with replacement, preserving local temporal dependence. The default block
    length is the median monthly cohort size of the reference.

    Returns
    -------
    dict
        ``{"psi": {...}, "ks": {...}}`` with the same fields as
        :func:`evaluation.resampling.bootstrap_ci`, plus block metadata.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    if n_resamples < 2:
        raise ValueError("Expected at least two bootstrap resamples.")
    generator = _check_rng(rng, seed)
    reference = _order(reference, date_col)
    target = _order(target, date_col)
    length = (
        default_row_block_length(reference, date_col)
        if block_length is None
        else max(1, int(block_length))
    )

    ref_values = _single_series(reference, date_col)
    tgt_values = _single_series(target, date_col)
    psi_point = compute_psi(ref_values, tgt_values, n_bins=n_bins)
    ks_point = compute_ks(ref_values, tgt_values)[0]
    psi_draws = np.empty(n_resamples, dtype=float)
    ks_draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ref_sample = _resample_rows(
            reference, length, reference.height, generator, stationary
        )
        tgt_sample = _resample_rows(
            target, length, target.height, generator, stationary
        )
        psi_draws[i] = compute_psi(
            _single_series(ref_sample, date_col),
            _single_series(tgt_sample, date_col),
            n_bins=n_bins,
        )
        ks_draws[i] = compute_ks(
            _single_series(ref_sample, date_col),
            _single_series(tgt_sample, date_col),
        )[0]

    alpha = (1.0 - confidence) / 2.0

    def summarize(point: float, draws: np.ndarray) -> dict[str, float]:
        lower, upper = np.quantile(draws, [alpha, 1.0 - alpha])
        return {
            "point_estimate": float(point),
            "bootstrap_mean": float(draws.mean()),
            "standard_error": float(draws.std(ddof=1)),
            "bias": float(draws.mean() - point),
            "lower": float(lower),
            "upper": float(upper),
            "n_resamples": float(n_resamples),
            "block_length": float(length),
            "reference_periods": float(len(time_blocks(reference, date_col=date_col))),
            "target_periods": float(len(time_blocks(target, date_col=date_col))),
            "reference_rows": float(reference.height),
            "target_rows": float(target.height),
        }

    return {"psi": summarize(psi_point, psi_draws), "ks": summarize(ks_point, ks_draws)}


def block_null_distribution(
    reference: pl.DataFrame,
    target_rows: int,
    n_bins: int = 10,
    n_resamples: int = 500,
    block_length: int | None = None,
    stationary: bool = False,
    date_col: str = "issue_d",
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """No-drift PSI/KS draws from block-resampled reference rows.

    Both samples are drawn from ``reference``. The actual sample has
    ``target_rows`` observations to match the monitoring window.
    """
    if target_rows < 1:
        raise ValueError("target_rows must be positive.")
    if n_resamples < 2:
        raise ValueError("Expected at least two resamples.")
    generator = _check_rng(rng, seed)
    reference = _order(reference, date_col)
    length = (
        default_row_block_length(reference, date_col)
        if block_length is None
        else max(1, int(block_length))
    )
    psi_draws = np.empty(n_resamples, dtype=float)
    ks_draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        expected = _resample_rows(
            reference, length, reference.height, generator, stationary
        )
        actual = _resample_rows(
            reference, length, target_rows, generator, stationary
        )
        psi_draws[i] = compute_psi(
            _single_series(expected, date_col),
            _single_series(actual, date_col),
            n_bins=n_bins,
        )
        ks_draws[i] = compute_ks(
            _single_series(expected, date_col),
            _single_series(actual, date_col),
        )[0]
    return {"psi": psi_draws, "ks": ks_draws}


def block_jackknife_psi(
    reference: pl.DataFrame,
    target: pl.DataFrame,
    n_bins: int = 10,
    block_length: int | None = None,
    date_col: str = "issue_d",
    epsilon: float = 1e-4,
) -> dict[str, float]:
    """Delete-a-block jackknife for the bias and variance of PSI.

    Non-overlapping blocks of consecutive loans are deleted from both samples
    in turn. The number of delete groups is limited by the shorter series.
    """
    reference = _order(reference, date_col)
    target = _order(target, date_col)
    length = (
        default_row_block_length(reference, date_col)
        if block_length is None
        else max(1, int(block_length))
    )
    groups = min(reference.height // length, target.height // length)
    ref_values = _single_series(reference, date_col)
    tgt_values = _single_series(target, date_col)
    full = compute_psi(ref_values, tgt_values, n_bins=n_bins, epsilon=epsilon)
    result: dict[str, float] = {
        "psi": float(full),
        "jackknife_mean": float("nan"),
        "bias": float("nan"),
        "variance": float("nan"),
        "standard_error": float("nan"),
        "n_groups": float(max(groups, 0)),
        "n_bins": float(n_bins),
        "block_length": float(length),
        "reference_periods": float(len(time_blocks(reference, date_col=date_col))),
        "target_periods": float(len(time_blocks(target, date_col=date_col))),
        "reference_rows": float(reference.height),
        "target_rows": float(target.height),
    }
    if groups < 2:
        return result

    replicates = np.empty(groups, dtype=float)
    for group in range(groups):
        ref_kept = pl.concat([
            reference.slice(0, group * length),
            reference.slice((group + 1) * length, reference.height),
        ])
        tgt_kept = pl.concat([
            target.slice(0, group * length),
            target.slice((group + 1) * length, target.height),
        ])
        replicates[group] = compute_psi(
            _single_series(ref_kept, date_col),
            _single_series(tgt_kept, date_col),
            n_bins=n_bins,
            epsilon=epsilon,
        )

    mean_replicate = float(replicates.mean())
    result.update(
        {
            "jackknife_mean": mean_replicate,
            "bias": float((groups - 1) * (mean_replicate - full)),
            "variance": float(
                (groups - 1)
                / groups
                * np.sum((replicates - mean_replicate) ** 2)
            ),
        }
    )
    result["standard_error"] = float(np.sqrt(result["variance"]))
    return result
