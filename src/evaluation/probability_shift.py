"""How drift moves the model's predicted probabilities across time windows.

The fixed logistic model is scored in each chronologically-ordered window and
the resulting predicted-probability distribution is compared against the
training reference. The shift is summarised with the score-level PSI and KS
(same statistics used for covariates, now applied to model output), the mean
predicted probability, and the AUC.

Two views are provided:

* ``window_shift_table``: the real train/test/validation partitions, showing
  how the actual (mild but present) drift moves the model's probabilities.
* ``scenario_shift_table``: simulated drift injected into ``validation_B`` at
  increasing strength ``k``, showing how each drift family (covariate shift,
  data-quality noise, label/concept drift) moves the score distribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from drift.metrics_computation import compute_ks, compute_psi
from drift.simulate import DEFAULT_NUMERIC_COLUMNS, make_scenario, split_validation
from training.logistic_regression import LogisticFit

from .performance import (
    build_design,
    fit_scoring_model,
    roc_auc,
    score_model,
)

SCORE_BINS = 20


def score_shift(reference_scores: np.ndarray, target_scores: np.ndarray, n_bins: int = SCORE_BINS) -> dict[str, float]:
    """Return the PSI, KS and KS p-value of a score distribution vs reference."""
    psi = compute_psi(reference_scores, target_scores, n_bins=n_bins)
    ks_stat, ks_pvalue = compute_ks(reference_scores, target_scores)
    return {
        "score_psi": float(psi),
        "score_ks": float(ks_stat),
        "score_ks_pvalue": float(ks_pvalue),
    }


def window_shift_table(loans: pl.DataFrame) -> tuple[pl.DataFrame, LogisticFit, list[str], np.ndarray]:
    """Score train/test/validation and measure each window's score shift.

    Returns
    -------
    (pl.DataFrame, LogisticFit, list[str], np.ndarray)
        The per-split shift table, the fitted model, the sparse-state list and
        the training reference scores (for downstream scenario scoring).
    """
    fit, sparse_states = fit_scoring_model(loans)
    design, predictors = build_design(loans, other_states=sparse_states)
    split_map = loans.select("issue_d", "split").unique()
    design = design.join(split_map, on="issue_d", how="left", validate="m:1")
    reference = design.filter(pl.col("split") == "train")
    ref_scores = score_model(fit, reference)
    ref_mean = 100.0 * float(ref_scores.mean())
    ref_rate = 100.0 * float(reference["loan_status"].mean())
    ref_auc = roc_auc(reference["loan_status"].to_numpy(), ref_scores)

    rows = [
        {
            "split": "train",
            "n_loans": reference.height,
            "default_rate_pct": ref_rate,
            "mean_predicted_pct": ref_mean,
            "score_psi": 0.0,
            "score_ks": 0.0,
            "score_ks_pvalue": 1.0,
            "delta_mean_predicted_pp": 0.0,
            "auc": ref_auc,
        }
    ]
    for split in ("test", "validation"):
        cohort = design.filter(pl.col("split") == split)
        scores = score_model(fit, cohort)
        labels = cohort["loan_status"].to_numpy()
        shift = score_shift(ref_scores, scores)
        rows.append(
            {
                "split": split,
                "n_loans": cohort.height,
                "default_rate_pct": 100.0 * float(labels.mean()),
                "mean_predicted_pct": 100.0 * float(scores.mean()),
                **shift,
                "delta_mean_predicted_pp": 100.0 * (float(scores.mean()) - float(ref_scores.mean())),
                "auc": roc_auc(labels, scores),
            }
        )
    table = pl.DataFrame(rows)
    return table, fit, sparse_states, ref_scores


def scenario_shift_table(
    loans: pl.DataFrame,
    fit: LogisticFit,
    sparse_states: Sequence[str],
    reference_scores: np.ndarray,
    kinds: Sequence[str] = ("mean_shift", "noise", "label_flip"),
    k_values: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    seeds: Sequence[int] = (0, 1, 2),
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Inject drift into ``validation_B`` and measure score shift vs train.

    ``k=0`` is the no-change control, so ``delta_mean_predicted_pp`` and
    ``delta_score_psi`` are reported too (increments over the own-adverse
    ``k=0`` baseline). ``label_flip`` changes only the labels, so the score
    distribution does not move but the AUC falls: concept drift that neither
    covariate PSI nor score PSI can see.
    """
    validation = loans.filter(pl.col("split") == "validation")
    _, validation_b = split_validation(validation)
    if columns is not None:
        numeric_columns = list(columns)
    else:
        numeric_columns = [name for name in DEFAULT_NUMERIC_COLUMNS if name in validation_b.columns]

    ref_mean = 100.0 * float(reference_scores.mean())
    rows: list[dict[str, object]] = []
    for kind in kinds:
        for k in k_values:
            for seed in seeds:
                scenario = make_scenario(
                    validation_b,
                    kind=kind,
                    k=float(k),
                    columns=numeric_columns if kind in {"mean_shift", "scale", "noise"} else None,
                    seed=int(seed),
                )
                design, _ = build_design(scenario, other_states=list(sparse_states))
                scores = score_model(fit, design)
                labels = scenario["loan_status"].to_numpy()
                shift = score_shift(reference_scores, scores)
                rows.append(
                    {
                        "kind": kind,
                        "k": float(k),
                        "seed": int(seed),
                        "n_loans": scenario.height,
                        "default_rate_pct": 100.0 * float(labels.mean()),
                        "mean_predicted_pct": 100.0 * float(scores.mean()),
                        "delta_mean_predicted_pp": 100.0 * float(scores.mean()) - ref_mean,
                        **shift,
                        "auc": roc_auc(labels, scores),
                    }
                )
    return pl.DataFrame(rows)


def scenario_shift_summary(scenarios: pl.DataFrame) -> pl.DataFrame:
    """Mean score-shift metrics per kind and k across seeds."""
    baseline = scenarios.filter(pl.col("k") == 0).select(
        "kind", "seed",
        pl.col("mean_predicted_pct").alias("base_mean_predicted_pct"),
        pl.col("score_psi").alias("base_score_psi"),
    )
    joined = scenarios.join(baseline, on=["kind", "seed"], how="left").with_columns(
        (pl.col("mean_predicted_pct") - pl.col("base_mean_predicted_pct")).alias("delta_mean_pp_vs_k0"),
        (pl.col("score_psi") - pl.col("base_score_psi")).alias("delta_score_psi_vs_k0"),
    )
    metrics = [
        "mean_predicted_pct",
        "delta_mean_predicted_pp",
        "delta_mean_pp_vs_k0",
        "score_psi",
        "delta_score_psi_vs_k0",
        "score_ks",
        "auc",
    ]
    return (
        joined.group_by(["kind", "k"], maintain_order=True)
        .agg(
            pl.len().alias("n_scenarios"),
            *[pl.col(metric).mean().alias(f"mean_{metric}") for metric in metrics],
        )
        .sort(["kind", "k"])
    )


def plot_score_distributions(
    loans: pl.DataFrame,
    fit: LogisticFit,
    sparse_states: Sequence[str],
    output_dir: Path,
) -> None:
    """Overlaid histograms of predicted probabilities for each window."""
    output_dir.mkdir(parents=True, exist_ok=True)
    design, _ = build_design(loans, other_states=list(sparse_states))
    split_map = loans.select("issue_d", "split").unique()
    design = design.join(split_map, on="issue_d", how="left", validate="m:1")
    scores = score_model(fit, design)
    design = design.with_columns(pl.Series("_score", scores, dtype=pl.Float64))

    colors = {"train": "#4472c4", "test": "#ed7d31", "validation": "#a5a5a5"}
    _, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for split in ("train", "test", "validation"):
        cohort = design.filter(pl.col("split") == split)
        axis.hist(
            cohort["_score"].to_numpy(),
            bins=60,
            density=True,
            alpha=0.55,
            color=colors[split],
            label=f"{split} (n={cohort.height:,})",
        )
    axis.set(
        xlabel="Probabilidad de incumplimiento predicha",
        ylabel="Densidad",
        title="Distribución de la probabilidad predicha por ventana",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    axis.figure.savefig(output_dir / "score_distribution_by_window.png", dpi=140)
    plt.close(axis.figure)


def plot_scenario_score_shift(
    summary: pl.DataFrame,
    output_dir: Path,
) -> None:
    """Mean predicted probability and score PSI versus k by drift kind."""
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")
    _, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for offset, (key, cohort) in enumerate(summary.group_by("kind", maintain_order=True)):
        kind = key[0]
        cohort = cohort.sort("k")
        left.plot(
            cohort["k"], cohort["mean_mean_predicted_pct"],
            marker="o", color=colors(offset % 10), label=kind,
        )
        right.plot(
            cohort["k"], cohort["mean_score_psi"],
            marker="o", color=colors(offset % 10), label=kind,
        )
    left.set(xlabel="Intensidad de drift k", ylabel="Probabilidad media predicha (%)")
    right.set(xlabel="Intensidad de drift k", ylabel="PSI del score")
    left.grid(alpha=0.25)
    right.grid(alpha=0.25)
    for axis in (left, right):
        axis.legend(fontsize=8)
    left.figure.savefig(output_dir / "scenario_score_shift_by_k.png", dpi=140)
    plt.close(left.figure)
