"""Bootstrap, jackknife and null-distribution utilities for drift statistics.

All functions use non-parametric resampling over the reference population
(training window), which is the population where no real drift exists. This
separates sampling noise from genuine distribution change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeAlias

import numpy as np
import polars as pl

from drift.metrics_computation import compute_ks, compute_psi

ArrayLike: TypeAlias = pl.Series | np.ndarray | Sequence[float]
Statistic: TypeAlias = Callable[[np.ndarray, np.ndarray], float]


def as_float_array(values: ArrayLike) -> np.ndarray:
    """Return a 1-D float array without nulls or non-finite values."""
    if isinstance(values, pl.Series):
        array = values.drop_nulls().to_numpy()
    else:
        array = np.asarray(values, dtype=float).ravel()
    array = array[np.isfinite(array)].astype(float, copy=False)
    if array.size == 0:
        raise ValueError("Expected at least one finite observation.")
    return array


def _psi_statistic(n_bins: int, epsilon: float = 1e-4) -> Statistic:
    def statistic(reference: np.ndarray, target: np.ndarray) -> float:
        return compute_psi(reference, target, n_bins=n_bins, epsilon=epsilon)

    return statistic


def _ks_statistic(reference: np.ndarray, target: np.ndarray) -> float:
    return compute_ks(reference, target)[0]


def _check_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Pass either rng or seed, not both.")
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def bootstrap_ci(
    reference: ArrayLike,
    target: ArrayLike,
    statistic: Statistic,
    n_resamples: int = 500,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    """Two-sample non-parametric bootstrap interval for a drift statistic.

    Both samples are resampled with replacement, which propagates the sampling
    uncertainty of the reference and of the monitoring window.

    Returns
    -------
    dict
        point_estimate, bootstrap_mean, standard_error, bias, lower, upper and
        n_resamples. ``bias`` is the bootstrap mean minus the point estimate.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    if n_resamples < 2:
        raise ValueError("Expected at least two bootstrap resamples.")
    ref = as_float_array(reference)
    tgt = as_float_array(target)
    generator = _check_rng(rng, seed)

    point = float(statistic(ref, tgt))
    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ref_sample = generator.choice(ref, size=ref.size, replace=True)
        tgt_sample = generator.choice(tgt, size=tgt.size, replace=True)
        draws[i] = statistic(ref_sample, tgt_sample)

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [alpha, 1.0 - alpha])
    return {
        "point_estimate": point,
        "bootstrap_mean": float(draws.mean()),
        "standard_error": float(draws.std(ddof=1)),
        "bias": float(draws.mean() - point),
        "lower": float(lower),
        "upper": float(upper),
        "n_resamples": float(n_resamples),
    }


def bootstrap_psi_ci(
    reference: ArrayLike,
    target: ArrayLike,
    n_bins: int = 10,
    n_resamples: int = 500,
    confidence: float = 0.95,
    **kwargs,
) -> dict[str, float]:
    """Bootstrap confidence interval for the Population Stability Index."""
    return bootstrap_ci(
        reference,
        target,
        statistic=_psi_statistic(n_bins),
        n_resamples=n_resamples,
        confidence=confidence,
        **kwargs,
    )


def bootstrap_ks_ci(
    reference: ArrayLike,
    target: ArrayLike,
    n_resamples: int = 500,
    confidence: float = 0.95,
    **kwargs,
) -> dict[str, float]:
    """Bootstrap confidence interval for the two-sample KS statistic."""
    return bootstrap_ci(
        reference,
        target,
        statistic=_ks_statistic,
        n_resamples=n_resamples,
        confidence=confidence,
        **kwargs,
    )


def null_distribution(
    reference: ArrayLike,
    statistic: Statistic,
    n_resamples: int = 500,
    reference_size: int | None = None,
    target_size: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Sampling distribution of a drift statistic under no drift.

    Two independent samples are drawn from the reference population with the
    requested sizes. Drawing both samples from ``reference`` makes the null
    hypothesis (same distribution) true by construction.
    """
    if n_resamples < 2:
        raise ValueError("Expected at least two resamples.")
    ref = as_float_array(reference)
    generator = _check_rng(rng, seed)
    n_ref = ref.size if reference_size is None else int(reference_size)
    n_tgt = ref.size if target_size is None else int(target_size)
    if n_ref <= 0 or n_tgt <= 0:
        raise ValueError("Sample sizes must be positive.")

    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ref_sample = generator.choice(ref, size=n_ref, replace=True)
        tgt_sample = generator.choice(ref, size=n_tgt, replace=True)
        draws[i] = statistic(ref_sample, tgt_sample)
    return draws


def psi_null_distribution(
    reference: ArrayLike,
    n_bins: int = 10,
    n_resamples: int = 500,
    **kwargs,
) -> np.ndarray:
    return null_distribution(
        reference, _psi_statistic(n_bins), n_resamples=n_resamples, **kwargs
    )


def ks_null_distribution(reference: ArrayLike, n_resamples: int = 500, **kwargs) -> np.ndarray:
    return null_distribution(reference, _ks_statistic, n_resamples=n_resamples, **kwargs)


def bootstrap_drift_ci(
    reference: ArrayLike,
    target: ArrayLike,
    n_bins: int = 10,
    n_resamples: int = 500,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, dict[str, float]]:
    """Bootstrap intervals for PSI and KS using the same resamples.

    Returns
    -------
    dict
        ``{"psi": {...}, "ks": {...}}`` where each inner dict has the keys of
        :func:`bootstrap_ci`.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    if n_resamples < 2:
        raise ValueError("Expected at least two bootstrap resamples.")
    ref = as_float_array(reference)
    tgt = as_float_array(target)
    generator = _check_rng(rng, seed)
    psi_point = compute_psi(ref, tgt, n_bins=n_bins)
    ks_point = compute_ks(ref, tgt)[0]
    psi_draws = np.empty(n_resamples, dtype=float)
    ks_draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ref_sample = generator.choice(ref, size=ref.size, replace=True)
        tgt_sample = generator.choice(tgt, size=tgt.size, replace=True)
        psi_draws[i] = compute_psi(ref_sample, tgt_sample, n_bins=n_bins)
        ks_draws[i] = compute_ks(ref_sample, tgt_sample)[0]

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
        }

    return {"psi": summarize(psi_point, psi_draws), "ks": summarize(ks_point, ks_draws)}


def drift_null_distribution(
    reference: ArrayLike,
    n_bins: int = 10,
    n_resamples: int = 500,
    reference_size: int | None = None,
    target_size: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Null draws of PSI and KS sharing the same resampled pairs."""
    if n_resamples < 2:
        raise ValueError("Expected at least two resamples.")
    ref = as_float_array(reference)
    generator = _check_rng(rng, seed)
    n_ref = ref.size if reference_size is None else int(reference_size)
    n_tgt = ref.size if target_size is None else int(target_size)
    if n_ref <= 0 or n_tgt <= 0:
        raise ValueError("Sample sizes must be positive.")
    psi_draws = np.empty(n_resamples, dtype=float)
    ks_draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ref_sample = generator.choice(ref, size=n_ref, replace=True)
        tgt_sample = generator.choice(ref, size=n_tgt, replace=True)
        psi_draws[i] = compute_psi(ref_sample, tgt_sample, n_bins=n_bins)
        ks_draws[i] = compute_ks(ref_sample, tgt_sample)[0]
    return {"psi": psi_draws, "ks": ks_draws}


def empirical_threshold(draws: Sequence[float], quantile: float = 0.95) -> float:
    """Return the requested quantile of a null distribution."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1).")
    values = np.asarray(draws, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Expected at least one finite value.")
    return float(np.quantile(values, quantile))


def jackknife_psi(
    reference: ArrayLike,
    target: ArrayLike,
    n_bins: int = 10,
    n_groups: int = 50,
    epsilon: float = 1e-4,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    """Delete-a-group jackknife for the bias and variance of PSI.

    Both samples are split into ``n_groups`` blocks. In replicate ``g`` the
    same block index is removed from each sample. The bias and variance
    formulas are the standard delete-a-group jackknife ones.
    """
    if n_groups < 2:
        raise ValueError("Expected at least two delete-a-group blocks.")
    ref = as_float_array(reference)
    tgt = as_float_array(target)
    if n_groups > min(ref.size, tgt.size):
        raise ValueError("n_groups cannot exceed the smallest sample size.")
    generator = _check_rng(rng, seed)
    ref = generator.permutation(ref)
    tgt = generator.permutation(tgt)

    ref_blocks = np.array_split(ref, n_groups)
    tgt_blocks = np.array_split(tgt, n_groups)
    full = compute_psi(ref, tgt, n_bins=n_bins, epsilon=epsilon)

    replicates = np.empty(n_groups, dtype=float)
    for g in range(n_groups):
        ref_kept = np.concatenate(
            [block for i, block in enumerate(ref_blocks) if i != g]
        )
        tgt_kept = np.concatenate(
            [block for i, block in enumerate(tgt_blocks) if i != g]
        )
        replicates[g] = compute_psi(ref_kept, tgt_kept, n_bins=n_bins, epsilon=epsilon)

    mean_replicate = float(replicates.mean())
    bias = float((n_groups - 1) * (mean_replicate - full))
    variance = float(
        (n_groups - 1) / n_groups * np.sum((replicates - mean_replicate) ** 2)
    )
    return {
        "psi": float(full),
        "jackknife_mean": mean_replicate,
        "bias": bias,
        "variance": variance,
        "standard_error": float(np.sqrt(variance)),
        "n_groups": float(n_groups),
        "n_bins": float(n_bins),
        "reference_size": float(ref.size),
        "target_size": float(tgt.size),
    }


def jackknife_grid(
    reference: ArrayLike,
    target: ArrayLike,
    sample_sizes: Sequence[int],
    bin_counts: Sequence[int],
    n_groups: int = 30,
    seed: int = 2026,
    n_replicates: int = 5,
) -> pl.DataFrame:
    """Bias and variance of PSI across sample sizes and bin counts.

    Each cell averages ``n_replicates`` independent subsamples, because a
    single delete-a-group jackknife estimate is itself noisy at small sizes.
    """
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive.")
    ref = as_float_array(reference)
    tgt = as_float_array(target)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for sample_size in sample_sizes:
        if sample_size > min(ref.size, tgt.size):
            raise ValueError("sample_size exceeds available observations.")
        for n_bins in bin_counts:
            replicates = []
            for _ in range(n_replicates):
                ref_sample = rng.choice(ref, size=sample_size, replace=False)
                tgt_sample = rng.choice(tgt, size=sample_size, replace=False)
                replicates.append(
                    jackknife_psi(
                        ref_sample,
                        tgt_sample,
                        n_bins=n_bins,
                        n_groups=min(n_groups, sample_size),
                        rng=rng,
                    )
                )
            averaged = {
                key: float(np.mean([result[key] for result in replicates]))
                for key in replicates[0]
            }
            rows.append(
                {
                    "sample_size": sample_size,
                    "n_bins": n_bins,
                    **averaged,
                    "n_replicates": n_replicates,
                }
            )
    return pl.DataFrame(rows)
