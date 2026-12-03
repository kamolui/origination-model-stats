"""Fixed-model AUC and rolling-origin performance evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import rankdata

from training.logistic_regression import LogisticFit, fit_logistic


def roc_auc(y_true: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Compute the ROC AUC with average ranks for tied scores.

    Equivalent to the Mann-Whitney U statistic divided by the number of
    positive-negative pairs. Returns ``nan`` when only one class is present.
    """
    labels = np.asarray(y_true, dtype=int).ravel()
    values = np.asarray(scores, dtype=float).ravel()
    if labels.size != values.size:
        raise ValueError("y_true and scores must have the same length.")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite.")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = labels.size - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(values, method="average")
    u_statistic = ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0
    return float(u_statistic / (n_positive * n_negative))


def select_sparse_states(loans: pl.DataFrame, minimum: int = 50) -> list[str]:
    """Return state indicators that are sparse in any monitoring window."""
    state_columns = sorted(name for name in loans.columns if name.startswith("addr_state_"))
    if "split" in loans.columns:
        state_counts = pl.concat([
            loans.filter(pl.col("split") == "train").select(pl.col(state_columns).sum()),
            loans.filter(pl.col("split") != "train")
            .group_by("issue_d")
            .agg(pl.col(state_columns).sum())
            .drop("issue_d"),
        ])
    else:
        state_counts = loans.select(pl.col(state_columns).sum())
    sparse = [name for name in state_columns if state_counts[name].min() < minimum]
    if "addr_state_CA" in sparse:
        raise ValueError("California must have sufficient counts in every window.")
    return sparse


def build_design(
    loans: pl.DataFrame,
    other_states: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Build the fixed logistic design used in the Task 9 notebook.

    Reference categories are left implicit: state California and 36-month
    terms. Continuous predictors are scaled to interpretable units. Pass
    ``other_states`` to keep the sparse-state grouping identical across
    training and simulated scoring frames.
    """
    state_columns = sorted(name for name in loans.columns if name.startswith("addr_state_"))
    if "addr_state_CA" not in state_columns:
        raise ValueError("Expected California as the reference state.")
    required = {
        "loan_amnt",
        "dti",
        "int_rate",
        "annual_inc",
        "term",
        "emp_length",
        "delinq_2yrs",
        "loan_status",
        "issue_d",
    }
    missing = required.difference(loans.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Group states that are sparse in any window into a single indicator so the
    # design keeps full column rank across small monthly fits.
    if other_states is None:
        other_states = select_sparse_states(loans)
    else:
        other_states = list(other_states)
        if "addr_state_CA" in other_states:
            raise ValueError("California cannot be part of the grouped states.")
    if any(name not in state_columns for name in other_states):
        raise ValueError("other_states contains unknown state indicators.")

    employment = pl.col("emp_length")
    design = loans.select(
        "issue_d",
        "loan_status",
        pl.lit(1.0).alias("intercept"),
        pl.col("loan_amnt") / 5_000,
        pl.col("dti") / 5,
        "int_rate",
        (pl.col("annual_inc") / 50_000).log(2),
        (pl.col("term") == 60).cast(pl.UInt8),
        *[
            (employment == level).fill_null(False).cast(pl.UInt8).alias(f"emp_length_{level}")
            for level in range(1, 11)
        ],
        employment.is_null().cast(pl.UInt8).alias("emp_length_missing"),
        "delinq_2yrs",
        *[
            name for name in state_columns
            if name != "addr_state_CA" and name not in other_states
        ],
        *(
            [pl.sum_horizontal(other_states).alias("addr_state_other")]
            if other_states else []
        ),
    )
    predictors = [name for name in design.columns if name not in {"issue_d", "loan_status"}]
    numeric = design.select(predictors).to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("Design contains null or non-finite values.")
    return design, predictors


def fit_fixed_model(design: pl.DataFrame, predictors: Sequence[str]) -> LogisticFit:
    """Fit the fixed reference model used to score every monitoring window."""
    train = design.filter(pl.col("issue_d") < date(2013, 1, 1))
    if train.is_empty():
        raise ValueError("Expected training loans before 2013.")
    return fit_logistic(train, predictors)


def fit_scoring_model(loans: pl.DataFrame) -> tuple[LogisticFit, list[str]]:
    """Fit the fixed scoring model and return the sparse-state grouping.

    Returns
    -------
    (LogisticFit, list[str])
        The fitted pre-2013 model and the ``other_states`` list that must be
        passed to :func:`build_design` when scoring cohorts or scenarios, so
        the design columns stay identical to those used at fitting time.
    """
    sparse_states = select_sparse_states(loans)
    design, predictors = build_design(loans, other_states=sparse_states)
    return fit_fixed_model(design, predictors), sparse_states


def score_model(fit: LogisticFit, design: pl.DataFrame) -> np.ndarray:
    """Return predicted default probabilities for a design frame."""
    matrix = design.select(list(fit.predictors)).to_numpy().astype(float)
    return expit(matrix @ fit.beta)


def auc_by_window(
    fit: LogisticFit,
    design: pl.DataFrame,
    frequency: str = "1mo",
) -> pl.DataFrame:
    """Score a fixed model in each calendar window and compute AUC."""
    scored = design.with_columns(
        pl.Series("_score", score_model(fit, design), dtype=pl.Float64),
        pl.col("issue_d").dt.truncate(frequency).alias("window"),
    )
    rows: list[dict[str, object]] = []
    for window, cohort in scored.group_by("window", maintain_order=True):
        window_value = window[0]
        labels = cohort["loan_status"].to_numpy()
        auc = roc_auc(labels, cohort["_score"].to_numpy())
        rows.append(
            {
                "window": window_value,
                "n_loans": cohort.height,
                "n_defaults": int(labels.sum()),
                "default_rate_pct": 100.0 * float(labels.mean()),
                "auc": auc,
            }
        )
    return pl.DataFrame(rows).sort("window")


def rolling_origin_auc(
    design: pl.DataFrame,
    predictors: Sequence[str],
    start: str | date = "2011-01-01",
    frequency: str = "3mo",
    min_train_loans: int = 10_000,
) -> pl.DataFrame:
    """Expanding-window, rolling-origin AUC that respects temporal order.

    Models are refit on all loans strictly before each origin window and
    evaluated on that window. Failed fits are reported with a ``status``
    column instead of aborting the series.
    """
    parsed_start = pl.Series([start]).str.to_date()[0] if isinstance(start, str) else start
    dated = design.with_columns(pl.col("issue_d").dt.truncate(frequency).alias("window"))
    windows = dated.filter(pl.col("window") >= parsed_start)["window"].unique().sort()
    rows: list[dict[str, object]] = []
    for window in windows:
        train = dated.filter(pl.col("issue_d") < window)
        test = dated.filter(pl.col("window") == window)
        labels = test["loan_status"].to_numpy()
        row: dict[str, object] = {
            "window": window,
            "n_train": train.height,
            "n_test": test.height,
            "n_test_defaults": int(labels.sum()),
        }
        if train.height < min_train_loans:
            row.update({"auc": float("nan"), "status": "insufficient_training_data"})
        elif test.height == 0 or labels.sum() in (0, test.height):
            row.update({"auc": float("nan"), "status": "single_class_window"})
        else:
            try:
                fit = fit_logistic(train, predictors)
            except (ValueError, RuntimeError) as error:
                row.update({"auc": float("nan"), "status": f"fit_failed: {error}"})
            else:
                row.update({
                    "auc": roc_auc(labels, score_model(fit, test)),
                    "status": "ok",
                })
        rows.append(row)
    return pl.DataFrame(rows).sort("window")
