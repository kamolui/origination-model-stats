
"""Fit unpenalized logistic regressions and compare their coefficients."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult, linprog, minimize
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class LogisticFit:
    """Store coefficients, model-based covariance, and fit diagnostics."""

    predictors: tuple[str, ...]
    beta: NDArray[np.float64]
    covariance: NDArray[np.float64]
    n_loans: int
    n_defaults: int
    n_iterations: int
    log_likelihood: float
    max_abs_score: float


def _check_separation(signed_design: NDArray[np.float64]) -> None:
    # A separating direction can be scaled to have a mean margin of at least one.
    margins = csr_matrix(-signed_design)
    constraints = vstack(
        [margins, csr_matrix(-signed_design.mean(axis=0, keepdims=True))],
        format="csr",
    )
    bounds = np.zeros(margins.shape[0] + 1)
    bounds[-1] = -1
    result = linprog(
        np.zeros(signed_design.shape[1]),
        A_ub=constraints,
        b_ub=bounds,
        bounds=(None, None),
        method="highs",
    )
    if result.success:
        raise ValueError("The design has complete or quasi-complete separation.")
    if result.status != 2:
        raise RuntimeError(f"Could not verify separation: {result.message}")


def _information(
    design: NDArray[np.float64], beta: NDArray[np.float64]
) -> NDArray[np.float64]:
    linear_predictor = design @ beta
    weights = expit(linear_predictor) * expit(-linear_predictor)
    return design.T @ (design * weights[:, None])


def _fit_likelihood(
    design: NDArray[np.float64],
    signed_design: NDArray[np.float64],
    score_tolerance: float,
    max_iterations: int,
) -> OptimizeResult:
    def objective(beta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        margin = signed_design @ beta
        loss = float(np.logaddexp(0, -margin).sum())
        gradient = -(signed_design.T @ expit(-margin))
        return loss, gradient

    def hessian(beta: NDArray[np.float64]) -> NDArray[np.float64]:
        return _information(design, beta)

    return minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        hess=hessian,
        method="trust-exact",
        options={"gtol": score_tolerance, "maxiter": max_iterations},
    )


def fit_logistic(
    data: pl.DataFrame,
    predictors: Sequence[str],
    target: str = "loan_status",
    score_tolerance: float = 1e-5,
    max_iterations: int = 100,
) -> LogisticFit:
    """Fit a logistic regression by unpenalized maximum likelihood.

    Parameters
    ----------
    data : pl.DataFrame
        One row per loan, with numeric predictors and a binary outcome.
    predictors : sequence of str
        Ordered predictor columns. Include the intercept column if needed.
    target : str
        Outcome column with both classes, encoded as 0 and 1.
    score_tolerance : float
        Maximum absolute gradient at convergence.
    max_iterations : int
        Maximum number of optimizer iterations.

    Returns
    -------
    LogisticFit
        Coefficients in predictor order, estimated covariance, and diagnostics.

    Raises
    ------
    ValueError
        If the design or outcome is invalid or the classes are separated.
    RuntimeError
        If separation, convergence, or covariance cannot be verified.
    """
    names = tuple(predictors)
    if not names or len(set(names)) != len(names) or target in names:
        raise ValueError("Expected unique predictors excluding the outcome.")
    design = np.asarray(data.select(names).to_numpy(), dtype=np.float64)
    outcome = data[target].to_numpy()
    if not np.isfinite(design).all() or set(np.unique(outcome)) != {0, 1}:
        raise ValueError("Expected a finite design and both outcome classes.")
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The design matrix must have full column rank.")

    signed_design = design * (2 * outcome.astype(np.float64) - 1)[:, None]
    _check_separation(signed_design)
    result = _fit_likelihood(design, signed_design, score_tolerance, max_iterations)
    max_abs_score = float(np.max(np.abs(result.jac)))
    if not result.success or not np.isfinite(result.fun) or not (
        max_abs_score <= score_tolerance
    ):
        raise RuntimeError(f"Logistic fit failed to converge: {result.message}")

    information = _information(design, result.x)
    try:
        covariance = cho_solve(cho_factor(information), np.eye(len(names)))
    except np.linalg.LinAlgError as error:
        raise RuntimeError("Could not invert the observed information.") from error
    if not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
        raise RuntimeError("Could not estimate finite, positive variances.")

    return LogisticFit(
        predictors=names,
        beta=result.x,
        covariance=(covariance + covariance.T) / 2,
        n_loans=len(outcome),
        n_defaults=int(outcome.sum()),
        n_iterations=int(result.nit),
        log_likelihood=-float(result.fun),
        max_abs_score=max_abs_score,
    )


def coefficient_table(fit: LogisticFit) -> pl.DataFrame:
    """Report coefficients, odds ratios, and individual 95% Wald intervals."""
    standard_error = np.sqrt(np.diag(fit.covariance))
    margin = norm.ppf(0.975) * standard_error
    return pl.DataFrame({
        "predictor": fit.predictors,
        "beta": fit.beta,
        "standard_error": standard_error,
        "lower_95": fit.beta - margin,
        "upper_95": fit.beta + margin,
        "odds_ratio": np.exp(fit.beta),
    })


def compare_coefficients(reference: LogisticFit, current: LogisticFit) -> pl.DataFrame:
    """Compare matching coefficients across two independent fitted samples.

    Returns
    -------
    pl.DataFrame
        One row per predictor. difference is current minus reference in log-odds
        units. lower_95 and upper_95 give the individual 95% Wald interval.
        odds_ratio_ratio is the ratio of the current and reference odds ratios.
    """
    if current.predictors != reference.predictors:
        raise ValueError("Both fits must share the same ordered predictors.")
    difference = current.beta - reference.beta
    standard_error = np.sqrt(np.diag(current.covariance + reference.covariance))
    margin = norm.ppf(0.975) * standard_error
    return pl.DataFrame({
        "predictor": current.predictors,
        "beta_reference": reference.beta,
        "beta_current": current.beta,
        "difference": difference,
        "standard_error": standard_error,
        "lower_95": difference - margin,
        "upper_95": difference + margin,
        "odds_ratio_ratio": np.exp(difference),
    }).with_columns(
        ((pl.col("lower_95") > 0) | (pl.col("upper_95") < 0)).alias("excludes_zero")
    )


def wald_block(
    fit: LogisticFit,
    coefficients: Sequence[str],
    reference: LogisticFit | None = None,
) -> tuple[float, int, float]:
    """Return the joint Wald statistic, degrees of freedom, and p-value."""
    if not coefficients or len(set(coefficients)) != len(coefficients):
        raise ValueError("Expected a block of unique coefficients.")
    positions = [fit.predictors.index(name) for name in coefficients]
    beta = fit.beta
    covariance = fit.covariance
    if reference is not None:
        if fit.predictors != reference.predictors:
            raise ValueError("Both fits must share the same ordered predictors.")
        beta = beta - reference.beta
        covariance = covariance + reference.covariance
    difference = beta[positions]
    block_covariance = covariance[np.ix_(positions, positions)]
    statistic = float(difference @ cho_solve(cho_factor(block_covariance), difference))
    degrees_of_freedom = len(positions)
    return statistic, degrees_of_freedom, float(chi2.sf(statistic, degrees_of_freedom))
