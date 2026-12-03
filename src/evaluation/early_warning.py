"""Sequential (online) drift monitoring: detection delay and lead time.

The question "can drift be alerted before it happens" is answered in two ways:

1. **Structural lead time.** The covariate-drift signal (PSI/KS on the
   applications) is computable at origination time, whereas the model's
   *realised* performance (default rate, AUC) can only be observed once the
   loan outcomes mature over the loan ``term`` (36-60 months). The alert
   therefore precedes the performance confirmation by the outcome-maturity
   horizon, which is measured directly from the ``term`` column.

2. **Detection delay.** On a controlled time series with a known drift onset,
   a covariate monitor (PSI against a moving-block-bootstrap null threshold)
   scans each arriving cohort. Accrual of the ramp lets us measure, in cohorts
   from the true onset, the detection lag (first post-onset alarm) and the
   confirmation lag (first post-onset AUC drop below a material threshold) and
   hence the lead time = confirmation lag - detection lag.

Cohorts are drawn as scattered monthly blocks (moving-block resampling), so the
no-drift phase has PSI near zero and preserves monthly autocorrelation. The
null threshold is calibrated with the same block scheme (Hyndman &
Athanasopoulos, FPP3 §12.5). Pre-onset alarms are reported as the in-control
false-alarm rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil

import numpy as np
import polars as pl

from drift.metrics_computation import compute_psi
from drift.simulate import make_scenario
from training.logistic_regression import LogisticFit

from .performance import build_design, roc_auc, score_model
from .resampling import empirical_threshold
from .timeseries import block_null_distribution, default_row_block_length


def psi_null_threshold(
    reference: pl.DataFrame,
    feature: str,
    target_rows: int,
    n_resamples: int = 200,
    seed: int = 2026,
) -> float:
    """Block-bootstrap q95 null threshold for PSI at the monitoring target size."""
    draws = block_null_distribution(
        reference.select(feature, "issue_d"),
        target_rows=target_rows,
        n_bins=10,
        n_resamples=n_resamples,
        seed=seed,
    )
    return empirical_threshold(draws["psi"], 0.95)


def maturity_horizon_table(loans: pl.DataFrame) -> pl.DataFrame:
    """Distribution of the loan term: the lag between signal and outcome.

    The covariate signal is available at origination; the default outcome of
    the same loans is realised only at maturity (``term`` months later). This is
    the structural lead time of a drift alert over a performance confirmation.
    """
    rows = []
    for term, cohort in loans.group_by("term", maintain_order=True):
        rows.append(
            {
                "term_months": int(term[0]),
                "n_loans": cohort.height,
                "share_pct": 100.0 * cohort.height / loans.height,
            }
        )
    counts = loans["term"].to_numpy()
    return pl.DataFrame(rows).with_columns(
        pl.lit(float(np.median(counts))).alias("median_term_months")
    ).sort("term_months")


def _block_resample(
    frame: pl.DataFrame,
    n_rows: int,
    block_length: int,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Resample ``n_rows`` by concatenating contiguous blocks (moving-block)."""
    count = frame.height
    length = max(1, min(int(block_length), count))
    n_blocks = int(ceil(n_rows / length))
    starts = rng.integers(0, count - length + 1, size=n_blocks)
    indices = np.concatenate(
        [np.arange(int(start), int(start) + length) for start in starts]
    )[:n_rows]
    return frame[np.asarray(indices)]


def simulate_stream(
    reference: pl.DataFrame,
    fit: LogisticFit,
    sparse_states: Sequence[str],
    feature: str,
    kind: str,
    n_pre: int,
    n_post: int,
    ramp_length: int,
    k_max: float,
    psi_threshold: float,
    cohort_size: int | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """Simulate a cohort stream with a ramping drift onset.

    Each cohort is a moving-block resample of the reference (scattered monthly
    blocks), so the no-drift phase has PSI near zero. Drift cohorts perturb the
    resampled cohort with ``kind`` at strength ``k`` that ramps linearly from 0
    to ``k_max`` over ``ramp_length`` cohorts, beginning at index ``n_pre``.
    """
    reference = reference.sort("issue_d")
    block_length = default_row_block_length(reference)
    if cohort_size is None:
        cohort_size = 3 * block_length
    rng = np.random.default_rng(seed)
    reference_values = reference[feature].drop_nulls()
    rows: list[dict[str, object]] = []
    for period in range(n_pre + n_post):
        cohort = _block_resample(reference, cohort_size, block_length, rng)
        is_drift = period >= n_pre
        k = 0.0
        if is_drift:
            k = k_max * min(1.0, (period - n_pre + 1) / ramp_length)
        if k > 0.0:
            cohort = make_scenario(
                cohort, kind=kind, k=k, columns=[feature],
                seed=int(seed * 10_000 + period),
            )
        psi = compute_psi(reference_values, cohort[feature].drop_nulls())
        design, _ = build_design(cohort, other_states=list(sparse_states))
        scores = score_model(fit, design)
        labels = cohort["loan_status"].to_numpy()
        rows.append(
            {
                "replicate": seed,
                "kind": kind,
                "period_index": period,
                "is_drift": is_drift,
                "drift_strength": k,
                "psi": float(psi),
                "alarm": float(psi) > psi_threshold,
                "auc": roc_auc(labels, scores),
                "default_rate_pct": 100.0 * float(labels.mean()),
            }
        )
    return pl.DataFrame(rows)


def lead_time_summary(
    streams: pl.DataFrame,
    reference_auc: float,
    degradation_threshold: float,
    n_pre: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Summarise detection and confirmation lags per drift kind.

    Detection and confirmation are measured on post-onset cohorts only; pre-onset
    alarms are recorded as the monitor's in-control false-alarm rate.
    """
    floor = reference_auc - degradation_threshold
    rows: list[dict[str, object]] = []
    for (kind, replicate), cohort in streams.group_by(["kind", "replicate"], maintain_order=True):
        pre = cohort.filter(pl.col("period_index") < n_pre)
        post = cohort.filter(pl.col("period_index") >= n_pre)
        post_alarms = post.filter(pl.col("alarm"))["period_index"]
        post_degraded = post.filter(pl.col("auc") < floor)["period_index"]
        detection_lag = float("nan") if post_alarms.is_empty() else float(post_alarms.min() - n_pre)
        confirmation_lag = float("nan") if post_degraded.is_empty() else float(post_degraded.min() - n_pre)
        lead = (
            float("nan")
            if np.isnan(detection_lag) or np.isnan(confirmation_lag)
            else confirmation_lag - detection_lag
        )
        rows.append(
            {
                "kind": kind,
                "replicate": replicate,
                "detection_lag": detection_lag,
                "confirmation_lag": confirmation_lag,
                "lead_time_periods": lead,
                "detected": not np.isnan(detection_lag),
                "degraded": not np.isnan(confirmation_lag),
                "false_alarm_pre": bool(pre["alarm"].any()),
            }
        )
    per_replicate = pl.DataFrame(rows)
    return (
        per_replicate.group_by("kind", maintain_order=True)
        .agg(
            pl.len().alias("n_replicates"),
            pl.col("detected").sum().alias("n_detected"),
            pl.col("degraded").sum().alias("n_degraded"),
            pl.col("false_alarm_pre").sum().alias("n_false_alarm_pre"),
            (pl.col("lead_time_periods").is_not_nan() & (pl.col("lead_time_periods") > 0))
            .sum()
            .alias("n_alerted_before_degradation"),
            pl.col("detection_lag").drop_nans().median().alias("median_detection_lag"),
            pl.col("confirmation_lag").drop_nans().median().alias("median_confirmation_lag"),
            pl.col("lead_time_periods").drop_nans().median().alias("median_lead_time_periods"),
        )
        .sort("kind"),
        per_replicate,
    )
