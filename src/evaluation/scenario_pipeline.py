"""Evaluate detectors and AUC on the controlled drift scenarios.

Implements readme tasks 5, 8, 10, 12, 13 and 14 on top of
``drift.simulate``. Two scenario sources are used:

* ``train_holdout``: a 10k random holdout of train, excluded from the base
  model. This is the clean no-drift control used to measure false alarms and
  power.
* ``validation``: ``validation_B``, which already drifts from train. It is
  used to show the effect of added perturbations on top of the natural drift,
  always reported relative to its own ``k=0``.

No-drift thresholds are bootstrapped on ``validation_A`` and on the training
population, never on the scenario source itself.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from drift.metrics_computation import compute_drift_summary
from drift.simulate import PROJECT_ROOT, generate_grid, split_validation
from evaluation.analysis import load_loans
from evaluation.detectors import bootstrap_proportion_ci
from evaluation.performance import (
    build_design,
    fit_fixed_model,
    roc_auc,
    score_model,
    select_sparse_states,
)
from evaluation.resampling import empirical_threshold
from evaluation.timeseries import block_null_distribution
from training.logistic_regression import LogisticFit

SCENARIO_DIR = PROJECT_ROOT / "src" / "data" / "scenarios"
RESULTS_DIR = PROJECT_ROOT / "results"
EVAL_FEATURES = ["loan_amnt", "int_rate", "annual_inc", "dti", "term", "emp_length"]
SOURCES = ("train_holdout", "validation")


def load_index(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing scenario index: {path}")
    return pl.read_csv(path, schema_overrides={"k": pl.Float64, "seed": pl.Int64})


def scenario_features(index: pl.DataFrame, available: Sequence[str]) -> list[str]:
    """Evaluation features: core set plus every perturbed column."""
    perturbed = {
        name
        for value in index["columns"].to_list()
        for name in str(value).split("|")
        if name
    }
    ordered = list(dict.fromkeys(EVAL_FEATURES + sorted(perturbed)))
    return [name for name in ordered if name in available]


def threshold_table(
    reference: pl.DataFrame,
    features: Sequence[str],
    target_size: int,
    source: str,
    n_resamples: int = 300,
    seed: int = 2026,
) -> pl.DataFrame:
    """Time-aware null PSI/KS thresholds from the training population.

    A moving-block bootstrap over time-ordered loans is used instead of the
    iid bootstrap, because loan cohorts are autocorrelated. ``validation_A`` is
    a single month and cannot identify temporal dependence, so the reference
    population is used as the no-drift source.
    """
    if target_size <= 0:
        raise ValueError("target_size must be positive.")
    rng = np.random.default_rng(seed)
    rows = []
    for feature in features:
        values = reference.select(feature, "issue_d")
        if values.drop_nulls().height == 0:
            continue
        draws = block_null_distribution(
            values,
            target_rows=target_size,
            n_bins=10,
            n_resamples=n_resamples,
            rng=rng,
        )
        rows.append(
            {
                "source": source,
                "feature": feature,
                "n_reference": values.height,
                "n_target": target_size,
                "psi_q95": empirical_threshold(draws["psi"], 0.95),
                "psi_q99": empirical_threshold(draws["psi"], 0.99),
                "ks_q95": empirical_threshold(draws["ks"], 0.95),
                "ks_q99": empirical_threshold(draws["ks"], 0.99),
                "psi_null_mean": float(draws["psi"].mean()),
                "ks_null_mean": float(draws["ks"].mean()),
                "n_resamples": n_resamples,
            }
        )
    return pl.DataFrame(rows)


def split_train_holdout(
    train: pl.DataFrame, n_holdout: int = 10_000, seed: int = 2026
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split train into the model-fitting population and a clean holdout."""
    if not 0 < n_holdout < train.height:
        raise ValueError("n_holdout must be between 1 and the training size.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(train.height)
    holdout_indices = np.sort(indices[:n_holdout])
    model_indices = np.sort(indices[n_holdout:])
    return train[model_indices], train[holdout_indices]


def evaluate_scenarios(
    reference: pl.DataFrame,
    fit: LogisticFit,
    index: pl.DataFrame,
    thresholds: pl.DataFrame,
    scenario_dir: Path,
    other_states: Sequence[str],
    source: str,
    n_bins: int = 10,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return per-feature detections and one summary row per scenario."""
    features = scenario_features(index, reference.columns)
    threshold_map = {
        row["feature"]: row for row in thresholds.iter_rows(named=True)
    }

    detail_rows: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []
    for row in index.iter_rows(named=True):
        scenario = pl.read_csv(
            scenario_dir / row["filename"], try_parse_dates=True
        )
        summary = compute_drift_summary(
            reference, scenario, columns=features, n_bins=n_bins
        )
        design, _ = build_design(scenario, other_states=other_states)
        scores = score_model(fit, design)
        labels = scenario["loan_status"].to_numpy()
        auc = roc_auc(labels, scores)

        feature_flags: list[dict[str, object]] = []
        for feature_row in summary.iter_rows(named=True):
            feature = feature_row["feature"]
            psi = float(feature_row["psi"])
            ks = float(feature_row["ks_statistic"])
            pvalue = float(feature_row["ks_pvalue"])
            limits = threshold_map.get(feature)
            if limits is None:
                continue
            detected = {
                "psi_fixed": psi > 0.25,
                "psi_empirical": psi > float(limits["psi_q95"]),
                "ks_fixed": pvalue < 0.05,
                "ks_empirical": ks > float(limits["ks_q95"]),
            }
            feature_flags.append(detected)
            detail_rows.append(
                {
                    "source": source,
                    "kind": row["kind"],
                    "k": float(row["k"]),
                    "seed": int(row["seed"]),
                    "feature": feature,
                    "psi": psi,
                    "psi_threshold": float(limits["psi_q95"]),
                    "ks_statistic": ks,
                    "ks_pvalue": pvalue,
                    "ks_threshold": float(limits["ks_q95"]),
                    "auc": auc,
                    **detected,
                }
            )

        def any_flag(name: str) -> bool:
            return any(flag[name] for flag in feature_flags)

        psi_values = [float(item["psi"]) for item in summary.iter_rows(named=True)]
        ks_values = [float(item["ks_statistic"]) for item in summary.iter_rows(named=True)]
        pvalues = [float(item["ks_pvalue"]) for item in summary.iter_rows(named=True)]
        scenario_rows.append(
            {
                "source": source,
                "kind": row["kind"],
                "k": float(row["k"]),
                "seed": int(row["seed"]),
                "columns": row["columns"],
                "n_rows": scenario.height,
                "default_rate_pct": 100.0 * float(labels.mean()),
                "base_default_rate_pct": float(row["base_default_rate_pct"]),
                "auc": auc,
                "max_psi": max(psi_values),
                "max_ks": max(ks_values),
                "min_ks_pvalue": min(pvalues),
                "psi_fixed": any_flag("psi_fixed"),
                "psi_empirical": any_flag("psi_empirical"),
                "ks_fixed": any_flag("ks_fixed"),
                "ks_empirical": any_flag("ks_empirical"),
            }
        )
    return pl.DataFrame(detail_rows), pl.DataFrame(scenario_rows)


def summarize(
    scenarios: pl.DataFrame,
    n_resamples: int = 1_000,
    seed: int = 2026,
) -> pl.DataFrame:
    """False-alarm/power table with bootstrap CIs and deltas vs ``k=0``."""
    baseline = scenarios.filter(pl.col("k") == 0).select(
        "source",
        "kind",
        "seed",
        pl.col("max_psi").alias("base_max_psi"),
        pl.col("auc").alias("base_auc"),
    )
    joined = scenarios.join(
        baseline, on=["source", "kind", "seed"], how="left"
    ).with_columns(
        (pl.col("max_psi") - pl.col("base_max_psi")).alias("delta_psi"),
        (pl.col("auc") - pl.col("base_auc")).alias("delta_auc"),
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for (source, kind, k), cohort in joined.group_by(
        ["source", "kind", "k"], maintain_order=True
    ):
        row: dict[str, object] = {
            "source": source,
            "kind": kind,
            "k": float(k),
            "n_scenarios": cohort.height,
            "mean_max_psi": float(cohort["max_psi"].mean()),
            "mean_delta_psi": float(cohort["delta_psi"].mean()),
            "mean_max_ks": float(cohort["max_ks"].mean()),
            "mean_auc": float(cohort["auc"].mean()),
            "mean_delta_auc": float(cohort["delta_auc"].mean()),
            "mean_default_rate_pct": float(cohort["default_rate_pct"].mean()),
        }
        for detector in ("psi_fixed", "psi_empirical", "ks_fixed", "ks_empirical"):
            rate, lower, upper = bootstrap_proportion_ci(
                cohort[detector].to_numpy(),
                n_resamples=n_resamples,
                rng=rng,
            )
            row[f"{detector}_rate"] = rate
            row[f"{detector}_lower"] = lower
            row[f"{detector}_upper"] = upper
        rows.append(row)
    return pl.DataFrame(rows).sort(["source", "kind", "k"])


def correlation_table(scenarios: pl.DataFrame) -> pl.DataFrame:
    """Spearman association between drift magnitude and AUC."""
    rows = []
    scopes: list[tuple[str, str, pl.DataFrame]] = []
    for (source,), cohort in scenarios.group_by(["source"], maintain_order=True):
        scopes.append((source, "all", cohort))
        scopes.extend(
            (source, key[0], group)
            for key, group in cohort.group_by("kind", maintain_order=True)
        )
    for source, scope, cohort in scopes:
        for statistic in ("max_psi", "max_ks"):
            paired = cohort.drop_nulls([statistic, "auc"])
            auc_range = (
                float(paired["auc"].max() - paired["auc"].min())
                if paired.height > 0 else 0.0
            )
            if (
                paired.height < 3
                or paired[statistic].n_unique() < 2
                or paired["auc"].n_unique() < 2
                or auc_range < 1e-4
            ):
                rho, pvalue = float("nan"), float("nan")
            else:
                rho, pvalue = spearmanr(paired[statistic], paired["auc"])
            rows.append(
                {
                    "source": source,
                    "scope": scope,
                    "drift_statistic": statistic,
                    "n_scenarios": paired.height,
                    "spearman_rho": float(rho),
                    "p_value": float(pvalue),
                }
            )
    return pl.DataFrame(rows)


def _markdown_table(frame: pl.DataFrame, columns: Sequence[str] | None = None, precision: int = 4) -> str:
    if frame.is_empty():
        return "_Sin datos._"
    selected = frame.select(columns) if columns else frame
    lines = [
        "| " + " | ".join(selected.columns) + " |",
        "| " + " | ".join("---" for _ in selected.columns) + " |",
    ]
    for row in selected.iter_rows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.{precision}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_findings(
    thresholds: pl.DataFrame,
    summary: pl.DataFrame,
    correlations: pl.DataFrame,
    validation_a: pl.DataFrame,
    validation_b: pl.DataFrame,
    holdout: pl.DataFrame,
    model_train: pl.DataFrame,
    path: Path,
    n_seeds: int,
) -> None:
    clean = summary.filter(pl.col("source") == "train_holdout")
    clean_zero = clean.filter(pl.col("k") == 0)
    clean_nonzero = clean.filter(pl.col("k") > 0)
    worst_auc = clean_nonzero.sort("mean_delta_auc").row(0, named=True)
    max_power = clean_nonzero.sort("psi_empirical_rate", descending=True).row(0, named=True)
    lines = [
        "# Simulación de drift · resultados",
        "",
        "Generado por `src/evaluation/run_scenarios.py`.",
        f"Semilla base 2026 · {n_seeds} semillas por celda.",
        "",
        "## Diseño",
        "",
        f"- Modelo base: {model_train.height:,} préstamos de train.",
        f"- Control limpio: {holdout.height:,} préstamos de train reservados para "
        "escenarios (no vistos por el modelo).",
        f"- validation_A: {validation_a.height:,} filas (un mes; se conserva como "
        "referencia de la partición, pero los umbrales usan `model_train` porque "
        "un solo mes no identifica la dependencia temporal).",
        f"- validation_B: {validation_b.height:,} filas para escenarios con drift natural.",
        "",
        "## Umbrales nulos",
        "",
        "El bootstrap por bloques se aplica sobre la población de entrenamiento "
        "(serie temporal), no sobre validation_A: un solo mes no permite estimar "
        "la dependencia temporal de las cohortes.",
        "",
        _markdown_table(
            thresholds,
            ["source", "feature", "n_reference", "n_target", "psi_q95", "ks_q95"],
        ),
        "",
        "## Control limpio: falsas alarmas y poder",
        "",
        "En `train_holdout` el `k=0` es un control sin drift: sus tasas de "
        "detección son las falsas alarmas. Para `k>0` las tasas son el poder.",
        "",
        _markdown_table(
            clean,
            [
                "kind",
                "k",
                "n_scenarios",
                "mean_max_psi",
                "mean_delta_psi",
                "mean_auc",
                "mean_delta_auc",
                "psi_fixed_rate",
                "psi_empirical_rate",
                "ks_fixed_rate",
                "ks_empirical_rate",
            ],
        ),
        "",
        "## Escenarios sobre validation (drift natural incluido)",
        "",
        "Aquí `k=0` ya no es cero: validation difiere de train. Por eso las "
        "conclusiones usan `mean_delta_psi` y `mean_delta_auc` respecto a su "
        "propio `k=0`.",
        "",
        _markdown_table(
            summary.filter(pl.col("source") == "validation"),
            [
                "kind",
                "k",
                "mean_max_psi",
                "mean_delta_psi",
                "mean_auc",
                "mean_delta_auc",
                "psi_fixed_rate",
                "psi_empirical_rate",
            ],
        ),
        "",
        "## Asociación entre drift y AUC",
        "",
        _markdown_table(correlations),
        "",
        "## Lectura de resultados",
        "",
        f"- En el control limpio (`train_holdout`, k=0), la regla fija PSI "
        f"alcanza una tasa de detección de "
        f"{float(clean_zero['psi_fixed_rate'].mean()):.3f} y la empírica "
        f"{float(clean_zero['psi_empirical_rate'].mean()):.3f}. Esas son las "
        "falsas alarmas.",
        f"- Mayor caída media de AUC en el control limpio: `{worst_auc['kind']}`, "
        f"k={float(worst_auc['k']):g}, delta AUC = "
        f"{float(worst_auc['mean_delta_auc']):.4f}.",
        f"- Mayor poder PSI empírico en el control limpio: `{max_power['kind']}`, "
        f"k={float(max_power['k']):g}, tasa = "
        f"{float(max_power['psi_empirical_rate']):.3f}.",
        "- `label_flip` cambia la tasa de incumplimiento sin mover covariables: "
        "el PSI no lo detecta, pero el AUC cae. Un detector de covariables no "
        "sustituye al monitoreo de desempeño.",
        "- `mean_shift` es un desplazamiento monótono: dispara el PSI pero casi no "
        "cambia el AUC, porque trasladar una variable no altera el orden de los "
        "scores. Es drift de covariables sin degradación de ranking.",
        "- `noise` sí cambia el orden de los scores: eleva el PSI y degrada el AUC. "
        "`category_mix` mueve el PSI y apenas el AUC.",
        "- Con pocas semillas por celda los intervalos bootstrap son anchos; las "
        "conclusiones son direccionales.",
        "",
        "## Limitaciones",
        "",
        "- El control limpio usa un holdout de 10k de train; el modelo se reajusta "
        "sin esas filas para evitar fuga de información.",
        "- validation ya difiere de train; sus resultados se interpretan como "
        "incrementos sobre su propio `k=0`.",
        "- Los escenarios perturban una familia de variables a la vez; no cubren "
        "cambios de concepto complejos salvo `label_flip`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(
    scenarios: pl.DataFrame,
    summary: pl.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")
    markers = {"train_holdout": "o", "validation": "^"}
    for statistic in ("max_psi", "max_ks"):
        _, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for offset, (key, cohort) in enumerate(
            scenarios.group_by(["source", "kind"], maintain_order=True)
        ):
            source, kind = key
            axis.scatter(
                cohort[statistic],
                cohort["auc"],
                s=22,
                alpha=0.7,
                color=colors(offset % 10),
                marker=markers.get(source, "o"),
                label=f"{source} · {kind}",
            )
        axis.set(
            xlabel="PSI máximo" if statistic == "max_psi" else "KS máximo",
            ylabel="AUC del modelo fijo",
            title=f"AUC frente a {statistic} por escenario",
        )
        axis.legend(fontsize=7, title="fuente · tipo")
        axis.grid(alpha=0.25)
        axis.figure.savefig(
            output_dir / f"scenario_auc_vs_{statistic}.png", dpi=140
        )
        plt.close(axis.figure)

    for metric, label in (("mean_max_psi", "PSI máximo medio"), ("mean_auc", "AUC medio")):
        _, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for offset, (key, cohort) in enumerate(
            summary.group_by(["source", "kind"], maintain_order=True)
        ):
            source, kind = key
            cohort = cohort.sort("k")
            axis.plot(
                cohort["k"],
                cohort[metric],
                marker=markers.get(source, "o"),
                linestyle="--" if source == "validation" else "-",
                color=colors(offset % 10),
                label=f"{source} · {kind}",
            )
        axis.set(
            xlabel="Intensidad k",
            ylabel=label,
            title=f"{label} por k, fuente y tipo de escenario",
        )
        axis.legend(fontsize=7, title="fuente · tipo")
        axis.grid(alpha=0.25)
        axis.figure.savefig(output_dir / f"scenario_{metric}_by_k.png", dpi=140)
        plt.close(axis.figure)


def run(
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_null: int = 300,
    n_holdout: int = 10_000,
    single_feature: bool = False,
    regenerate: bool = True,
    scenario_dir: Path = SCENARIO_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, pl.DataFrame]:
    loans = load_loans()
    train = loans.filter(pl.col("split") == "train")
    validation = loans.filter(pl.col("split") == "validation")
    model_train, holdout = split_train_holdout(train, n_holdout=n_holdout)
    validation_a, validation_b = split_validation(validation)
    results_dir.mkdir(parents=True, exist_ok=True)

    directories = {
        "train_holdout": scenario_dir / "train_holdout",
        "validation": scenario_dir / "validation",
    }
    sources = {
        "train_holdout": holdout,
        "validation": validation_b,
    }
    indexes: dict[str, pl.DataFrame] = {}
    for source in SOURCES:
        directory = directories[source]
        index_path = directory / "scenarios_index.csv"
        if regenerate or not index_path.exists():
            print(f"Generating {source} scenarios...")
            generate_grid(
                sources[source],
                output_dir=directory,
                seeds=seeds,
                single_feature=single_feature,
            )
        indexes[source] = load_index(index_path).with_columns(
            pl.lit(source).alias("source")
        )

    sparse_states = select_sparse_states(loans)
    design, predictors = build_design(model_train, other_states=sparse_states)
    fit = fit_fixed_model(design, predictors)

    print("Bootstrapping null thresholds...")
    all_features = sorted(
        set(
            feature
            for index in indexes.values()
            for feature in scenario_features(index, model_train.columns)
        )
    )
    threshold_frames = [
        threshold_table(
            model_train,
            all_features,
            target_size=holdout.height,
            source="train_holdout",
            n_resamples=n_null,
            seed=2026,
        ),
        threshold_table(
            model_train,
            all_features,
            target_size=validation_b.height,
            source="validation",
            n_resamples=n_null,
            seed=2026,
        ),
    ]
    thresholds = pl.concat(threshold_frames)
    thresholds.write_csv(results_dir / "scenario_thresholds.csv")

    details: list[pl.DataFrame] = []
    scenario_frames: list[pl.DataFrame] = []
    for source in SOURCES:
        print(f"Evaluating {indexes[source].height} {source} scenarios...")
        source_thresholds = thresholds.filter(pl.col("source") == source)
        detail, scenarios = evaluate_scenarios(
            reference=model_train,
            fit=fit,
            index=indexes[source].drop("source"),
            thresholds=source_thresholds,
            scenario_dir=directories[source],
            other_states=sparse_states,
            source=source,
        )
        details.append(detail)
        scenario_frames.append(scenarios)
    detail_table = pl.concat(details)
    scenario_table = pl.concat(scenario_frames)
    detail_table.write_csv(results_dir / "scenario_detections.csv")
    scenario_table.write_csv(results_dir / "scenario_summary.csv")

    summary = summarize(scenario_table)
    summary.write_csv(results_dir / "scenario_detector_summary.csv")
    correlations = correlation_table(scenario_table)
    correlations.write_csv(results_dir / "scenario_auc_correlations.csv")

    print("Writing plots and findings...")
    make_plots(scenario_table, summary, results_dir)
    write_findings(
        thresholds,
        summary,
        correlations,
        validation_a,
        validation_b,
        holdout,
        model_train,
        results_dir / "scenario_findings.md",
        n_seeds=len(seeds),
    )
    print(f"Scenario results written to {results_dir}")
    return {
        "thresholds": thresholds,
        "detections": detail_table,
        "scenarios": scenario_table,
        "summary": summary,
        "correlations": correlations,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--null", type=int, default=300)
    parser.add_argument("--holdout", type=int, default=10_000)
    parser.add_argument("--single-feature", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args(argv)
    run(
        seeds=tuple(range(args.seeds)),
        n_null=args.null,
        n_holdout=args.holdout,
        single_feature=args.single_feature,
        regenerate=not args.skip_generate,
    )


if __name__ == "__main__":
    main()
