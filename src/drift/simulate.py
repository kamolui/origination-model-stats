"""Simulated drift scenarios with known, controlled perturbations.

This module implements readme task 10: generate no-change controls and
scenarios with known shifts from the monitoring population so detector power
and the link between drift and AUC can be measured.

All perturbations are scaled by each column's own standard deviation, so a
value of ``k`` means the same thing across features. ``k == 0`` always returns
an exact copy of the input (the no-change control).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENARIO_DIR = PROJECT_ROOT / "src" / "data" / "scenarios"

KINDS = ("mean_shift", "scale", "noise", "category_mix", "label_flip")
K_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
DEFAULT_NUMERIC_COLUMNS = ("loan_amnt", "int_rate", "annual_inc", "dti")
POSITIVE_COLUMNS = frozenset({"loan_amnt", "int_rate", "annual_inc"})
NONNEGATIVE_COLUMNS = frozenset({"dti", "delinq_2yrs"})
ONE_HOT_COLUMNS = frozenset({"loan_status"})


def make_scenario(
    frame: pl.DataFrame,
    kind: str,
    k: float,
    columns: Sequence[str] | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """Return a perturbed copy of ``frame`` with effect strength ``k``.

    Parameters
    ----------
    frame : pl.DataFrame
        Source population (normally ``validation_B``). The input is never
        mutated.
    kind : {"mean_shift", "scale", "noise", "category_mix", "label_flip"}
        Perturbation family.
    k : float
        Non-negative effect strength. ``0`` returns an exact copy.
    columns : sequence of str, optional
        Columns to perturb. Defaults to the main numeric features for numeric
        kinds and to ``term`` plus prevalent state indicators for
        ``category_mix``.
    seed : int
        Seed for the random generator.

    Returns
    -------
    pl.DataFrame
        The perturbed scenario with clipping and discrete values enforced.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown scenario kind: {kind!r}. Choose from {KINDS}.")
    if k < 0:
        raise ValueError("k must be non-negative.")
    if k == 0:
        return frame.clone()

    rng = np.random.default_rng(seed)
    if kind in {"mean_shift", "scale", "noise"}:
        selected = list(columns) if columns is not None else list(DEFAULT_NUMERIC_COLUMNS)
        missing = [name for name in selected if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns for {kind}: {missing}")
        return _apply_numeric_perturbation(frame, kind, float(k), selected, rng)

    if kind == "category_mix":
        selected = (
            list(columns)
            if columns is not None
            else _default_category_columns(frame)
        )
        if not selected:
            raise ValueError("No categorical columns available for category_mix.")
        return _apply_category_mix(frame, float(k), selected, rng)

    return _apply_label_flip(frame, float(k), rng)


def _apply_numeric_perturbation(
    frame: pl.DataFrame,
    kind: str,
    k: float,
    columns: Sequence[str],
    rng: np.random.Generator,
) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    for name in columns:
        column = pl.col(name)
        if kind == "mean_shift":
            expression = column + k * column.std()
        elif kind == "scale":
            expression = column.mean() + (column - column.mean()) * (1.0 + k)
        else:
            standard_deviation = frame[name].std()
            sigma = k * (0.0 if standard_deviation is None else float(standard_deviation))
            noise = pl.Series(name, rng.normal(0.0, sigma, frame.height), dtype=pl.Float64)
            expression = column + noise
        expressions.append(expression.alias(name))
    perturbed = frame.with_columns(expressions)
    return enforce_bounds(perturbed, columns)


def _default_category_columns(frame: pl.DataFrame) -> list[str]:
    columns: list[str] = []
    if "term" in frame.columns:
        columns.append("term")
    state_columns = [name for name in frame.columns if name.startswith("addr_state_")]
    prevalence = frame.select(
        [pl.col(name).mean().alias(name) for name in state_columns]
    ).row(0, named=True)
    prevalent = sorted(
        (name for name in state_columns if float(prevalence[name] or 0.0) >= 0.02),
        key=lambda name: float(prevalence[name]),
        reverse=True,
    )
    return columns + prevalent[:3]


def _apply_category_mix(
    frame: pl.DataFrame,
    k: float,
    columns: Sequence[str],
    rng: np.random.Generator,
) -> pl.DataFrame:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns for category_mix: {missing}")

    score = np.zeros(frame.height, dtype=float)
    for name in columns:
        values = frame[name].to_numpy()
        if name.startswith("addr_state_") or name in ONE_HOT_COLUMNS:
            score += (values == 1).astype(float)
        else:
            modes = frame[name].drop_nulls().mode()
            focal = float(modes[0]) if modes.len() else float(np.nanmin(values))
            score += (values == focal).astype(float)

    weights = 1.0 + k * score
    probabilities = weights / weights.sum()
    indices = rng.choice(frame.height, size=frame.height, replace=True, p=probabilities)
    return enforce_bounds(frame[np.asarray(indices)], columns)


def _apply_label_flip(
    frame: pl.DataFrame,
    k: float,
    rng: np.random.Generator,
) -> pl.DataFrame:
    if "loan_status" not in frame.columns:
        raise ValueError("label_flip requires a loan_status column.")
    labels = frame["loan_status"].to_numpy().astype(np.int8, copy=True)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("loan_status must be encoded as 0/1.")
    base_rate = float(labels.mean())
    target_rate = min(base_rate * (1.0 + k), 1.0)
    flips = int(round((target_rate - base_rate) * labels.size))
    if flips > 0:
        zeros = np.flatnonzero(labels == 0)
        flips = min(flips, zeros.size)
        chosen = rng.choice(zeros, size=flips, replace=False)
        labels[chosen] = 1
    return frame.with_columns(
        pl.Series("loan_status", labels, dtype=frame["loan_status"].dtype)
    )


def enforce_bounds(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Clip perturbed values to valid ranges and keep discrete columns discrete."""
    expressions: list[pl.Expr] = []
    for name in columns:
        if name not in frame.columns:
            continue
        dtype = frame[name].dtype
        column = pl.col(name)
        if name in POSITIVE_COLUMNS:
            expression = pl.when(column < 0.01).then(0.01).otherwise(column)
        elif name in NONNEGATIVE_COLUMNS:
            expression = pl.when(column < 0).then(0.0).otherwise(column).round(0)
        elif name == "term":
            expression = pl.when(column.round(0) < 48).then(36).otherwise(60)
        elif name == "emp_length":
            expression = column.round(0).clip(0, 10)
        elif name.startswith("addr_state_") or name in ONE_HOT_COLUMNS:
            expression = column.round(0).clip(0, 1)
        else:
            continue
        expressions.append(expression.cast(dtype).alias(name))
    return frame.with_columns(expressions) if expressions else frame


def split_validation(
    validation: pl.DataFrame,
    fraction: float = 0.5,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split validation once into a null-bootstrap half and a scenario half.

    ``validation_A`` is used to estimate no-drift thresholds (tasks 5 and 8);
    ``validation_B`` is the only source for simulated scenarios (task 10).
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1).")
    if validation.is_empty():
        raise ValueError("Expected a non-empty validation frame.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(validation.height)
    cutoff = int(round(validation.height * fraction))
    return (
        validation[np.sort(indices[:cutoff])],
        validation[np.sort(indices[cutoff:])],
    )


def default_columns(frame: pl.DataFrame, kind: str, single_feature: bool = False) -> list[str]:
    """Columns perturbed by the default grid for a scenario kind."""
    if kind == "category_mix":
        return ["term"] if single_feature else _default_category_columns(frame)
    return ["int_rate"] if single_feature else list(DEFAULT_NUMERIC_COLUMNS)


def generate_grid(
    validation_b: pl.DataFrame,
    output_dir: Path = DEFAULT_SCENARIO_DIR,
    kinds: Sequence[str] = KINDS,
    k_values: Sequence[float] = K_GRID,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    single_feature: bool = False,
) -> pl.DataFrame:
    """Write every scenario CSV and return the scenario index."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_rate = 100.0 * float(validation_b["loan_status"].mean())
    rows: list[dict[str, object]] = []
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"Unknown scenario kind: {kind!r}.")
        columns = default_columns(validation_b, kind, single_feature)
        for k in k_values:
            for seed in seeds:
                scenario = make_scenario(
                    validation_b, kind=kind, k=float(k), columns=columns, seed=int(seed)
                )
                filename = f"{kind}_k{k:g}_s{seed}.csv"
                scenario.write_csv(output_dir / filename)
                rows.append(
                    {
                        "kind": kind,
                        "k": float(k),
                        "seed": int(seed),
                        "columns": "|".join(columns),
                        "n_rows": scenario.height,
                        "base_default_rate_pct": base_rate,
                        "new_default_rate_pct": 100.0
                        * float(scenario["loan_status"].mean()),
                        "filename": filename,
                    }
                )
    index = pl.DataFrame(rows)
    index.write_csv(output_dir / "scenarios_index.csv")
    return index


def load_validation(data_dir: Path | None = None) -> pl.DataFrame:
    """Load the curated validation split used as the scenario source."""
    directory = PROJECT_ROOT / "src" / "data" if data_dir is None else data_dir
    path = directory / "credito_2008_2013_validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing validation dataset: {path}")
    return pl.read_csv(path, try_parse_dates=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SCENARIO_DIR)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--single-feature", action="store_true")
    args = parser.parse_args(argv)

    validation = load_validation()
    _, validation_b = split_validation(validation)
    index = generate_grid(
        validation_b,
        output_dir=args.output_dir,
        seeds=tuple(range(args.seeds)),
        single_feature=args.single_feature,
    )
    print(
        f"{index.height} scenarios written to {args.output_dir} "
        f"({validation_b.height} source rows per scenario)."
    )


if __name__ == "__main__":
    main()
