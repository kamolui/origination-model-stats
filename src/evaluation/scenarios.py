"""Controlled drift scenarios with known effect sizes.

Scenarios are generated from the reference population and are kept separate
from the resamples used to build empirical thresholds. A scenario with
``effect_size == 0`` is a no-change replication; positive effects add a
location shift measured in reference standard deviations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from drift.metrics_computation import compute_ks, compute_psi

from .resampling import ArrayLike, as_float_array


def shift_sample(
    reference: ArrayLike,
    n_samples: int,
    effect_size: float,
    rng: np.random.Generator,
    kind: str = "location",
) -> np.ndarray:
    """Draw a sample from ``reference`` and apply a known shift.

    Parameters
    ----------
    reference : array-like
        Population used as the source of the scenario.
    n_samples : int
        Number of observations to draw.
    effect_size : float
        Shift magnitude in reference standard deviations.
    rng : numpy.random.Generator
        Random generator. Use an independent seed from the threshold study.
    kind : {"location", "scale", "category"}
        Location adds ``effect_size * sd`` to every draw. Scale multiplies
        deviations from the mean by ``1 + effect_size``. Category replaces a
        fraction ``min(0.25 * effect_size, 1)`` of draws with the maximum
        observed category, which is the appropriate manipulation for discrete
        features such as term or employment length.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if effect_size < 0:
        raise ValueError("effect_size must be non-negative.")
    values = as_float_array(reference)
    sample = rng.choice(values, size=n_samples, replace=True)
    if kind == "location":
        return sample + effect_size * float(values.std(ddof=1))
    if kind == "scale":
        mean = float(values.mean())
        return mean + (sample - mean) * (1.0 + effect_size)
    if kind == "category":
        fraction = min(0.25 * effect_size, 1.0)
        mask = rng.random(n_samples) < fraction
        sample = sample.copy()
        sample[mask] = float(values.max())
        return sample
    raise ValueError(f"Unknown scenario kind: {kind}")


def scenario_statistics(
    reference: ArrayLike,
    effect_sizes: Sequence[float],
    n_scenarios: int,
    n_bins: int = 10,
    reference_size: int | None = None,
    target_size: int | None = None,
    kind: str = "location",
    seed: int = 7,
) -> pl.DataFrame:
    """Compute PSI and KS for replicated scenarios of known effect size.

    Returns one row per scenario with columns: ``effect_size``, ``replicate``,
    ``psi``, ``ks_statistic`` and ``ks_pvalue``.
    """
    if n_scenarios < 1:
        raise ValueError("Expected at least one scenario.")
    values = as_float_array(reference)
    n_ref = values.size if reference_size is None else int(reference_size)
    n_tgt = values.size if target_size is None else int(target_size)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for effect in effect_sizes:
        if effect < 0:
            raise ValueError("effect_sizes must be non-negative.")
        for replicate in range(n_scenarios):
            ref_sample = rng.choice(values, size=n_ref, replace=True)
            tgt_sample = shift_sample(values, n_tgt, effect, rng, kind=kind)
            ks_stat, ks_pvalue = compute_ks(ref_sample, tgt_sample)
            rows.append(
                {
                    "effect_size": float(effect),
                    "replicate": float(replicate),
                    "psi": float(compute_psi(ref_sample, tgt_sample, n_bins=n_bins)),
                    "ks_statistic": float(ks_stat),
                    "ks_pvalue": float(ks_pvalue),
                }
            )
    return pl.DataFrame(rows)
