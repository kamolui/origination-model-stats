"""Conventional versus empirical drift detectors and their operating curves."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

Rule: Callable[[pl.DataFrame], np.ndarray]


@dataclass(frozen=True)
class Thresholds:
    """Empirical alarm thresholds estimated under the no-drift null."""

    psi: Mapping[str, float]
    ks: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.psi or not self.ks:
            raise ValueError("Expected non-empty PSI and KS threshold maps.")
        if set(self.psi) != set(self.ks):
            raise ValueError("PSI and KS thresholds must cover the same features.")


def fixed_psi_rule(threshold: float = 0.25) -> Rule:
    """Conventional fixed PSI rule."""

    def rule(stats: pl.DataFrame) -> np.ndarray:
        return stats["psi"].to_numpy() > threshold

    return rule


def fixed_ks_pvalue_rule(alpha: float = 0.05) -> Rule:
    """Conventional two-sample KS test rule based on the p-value."""

    def rule(stats: pl.DataFrame) -> np.ndarray:
        return stats["ks_pvalue"].to_numpy() < alpha

    return rule


def empirical_psi_rule(thresholds: Mapping[str, float]) -> Rule:
    """Alarm when PSI exceeds the feature-specific null quantile."""

    def rule(stats: pl.DataFrame) -> np.ndarray:
        values = stats["psi"].to_numpy()
        cutoffs = np.array(
            [thresholds[feature] for feature in stats["feature"].to_list()],
            dtype=float,
        )
        return values > cutoffs

    return rule


def empirical_ks_rule(thresholds: Mapping[str, float]) -> Rule:
    """Alarm when the KS statistic exceeds the feature-specific null quantile."""

    def rule(stats: pl.DataFrame) -> np.ndarray:
        values = stats["ks_statistic"].to_numpy()
        cutoffs = np.array(
            [thresholds[feature] for feature in stats["feature"].to_list()],
            dtype=float,
        )
        return values > cutoffs

    return rule


def bootstrap_proportion_ci(
    flags: Sequence[bool] | np.ndarray,
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """Return (rate, lower, upper) for a proportion using a bootstrap interval."""
    values = np.asarray(flags, dtype=bool)
    if values.size == 0:
        raise ValueError("Expected at least one flag.")
    if n_resamples < 2:
        raise ValueError("Expected at least two resamples.")
    if rng is None:
        rng = np.random.default_rng(seed)
    rate = float(values.mean())
    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        draws[i] = rng.choice(values, size=values.size, replace=True).mean()
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [alpha, 1.0 - alpha])
    return rate, float(lower), float(upper)


def evaluate_rules(
    stats: pl.DataFrame,
    rules: Mapping[str, Rule],
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> pl.DataFrame:
    """Evaluate rules across scenario effect sizes.

    Parameters
    ----------
    stats : pl.DataFrame
        Scenario statistics with ``effect_size`` and the columns consumed by
        the rules (``psi``, ``ks_statistic``, ``ks_pvalue``).
    rules : mapping of str to Rule
        Named detector rules.

    Returns
    -------
    pl.DataFrame
        One row per rule and effect size with the detection rate and its
        bootstrap interval. Rows with ``effect_size == 0`` estimate the
        false-alarm rate; the rest estimate power.
    """
    required = {"effect_size", "psi", "ks_statistic", "ks_pvalue"}
    missing = required.difference(stats.columns)
    if missing:
        raise ValueError(f"Missing scenario columns: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    effects = sorted(stats["effect_size"].unique().to_list())
    for name, rule in rules.items():
        flags = np.asarray(rule(stats), dtype=bool)
        for effect in effects:
            mask = stats["effect_size"].to_numpy() == effect
            rate, lower, upper = bootstrap_proportion_ci(
                flags[mask],
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
            rows.append(
                {
                    "rule": name,
                    "effect_size": float(effect),
                    "is_false_alarm": float(effect) == 0.0,
                    "n_scenarios": int(mask.sum()),
                    "detection_rate": rate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                }
            )
    return pl.DataFrame(rows)


def operating_point_table(evaluation: pl.DataFrame) -> pl.DataFrame:
    """Summarize false-alarm rate and power per rule.

    Single-effect rules (PSI and KS) are compared at every effect size;
    multi-feature empirical rules are aggregated over features before calling
    this function.
    """
    false_alarms = (
        evaluation.filter(pl.col("is_false_alarm"))
        .select(
            "rule",
            pl.col("detection_rate").alias("false_alarm_rate"),
            pl.col("ci_lower").alias("false_alarm_lower"),
            pl.col("ci_upper").alias("false_alarm_upper"),
        )
    )
    power = (
        evaluation.filter(~pl.col("is_false_alarm"))
        .select("rule", "effect_size", "detection_rate")
        .pivot(on="effect_size", index="rule", values="detection_rate")
        .rename(
            {
                str(effect): f"power_{effect}"
                for effect in evaluation["effect_size"].unique().sort().to_list()
                if effect != 0
            }
        )
    )
    return false_alarms.join(power, on="rule", how="left")
