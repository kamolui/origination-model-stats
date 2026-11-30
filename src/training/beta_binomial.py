"""Estimate cohort default rates and compare independent Beta posteriors."""

from math import isfinite, sqrt
from numbers import Integral

import numpy as np
from scipy.stats import beta


def estimate_posterior(
    n_defaults: int, n_loans: int, a: float = 1, b: float = 1
) -> dict[str, float]:
    """Update a Beta prior using observed default and loan counts.

    Returns
    -------
    dict[str, float]
        alpha and beta are the posterior shape parameters. posterior_mean_pct
        is the posterior mean. posterior_lower_pct and posterior_upper_pct
        are the endpoints of the central 95% credible interval, in percent.
    """
    if (
        not isinstance(n_defaults, Integral)
        or not isinstance(n_loans, Integral)
        or n_loans <= 0
        or not 0 <= n_defaults <= n_loans
    ):
        raise ValueError("Expected integer counts: 0 <= defaults <= loans, loans > 0.")
    if not all(isfinite(value) and value > 0 for value in (a, b)):
        raise ValueError("Prior parameters must be positive and finite.")

    alpha = a + n_defaults
    posterior_beta = b + n_loans - n_defaults
    lower, upper = beta.ppf([0.025, 0.975], alpha, posterior_beta)
    return {
        "alpha": alpha,
        "beta": posterior_beta,
        "posterior_mean_pct": 100 * alpha / (alpha + posterior_beta),
        "posterior_lower_pct": lower * 100,
        "posterior_upper_pct": upper * 100,
    }


def compare_posteriors(
    reference: dict[str, float],
    current: dict[str, float],
    rng: np.random.Generator,
    n_draws: int,
) -> dict[str, float]:
    """Compare independent posterior rates for two disjoint cohorts.

    Returns
    -------
    dict[str, float]
        prob_increase is the probability of an increase on the 0-1 scale.
        difference_pp is the current mean minus the reference mean.
        lower_95_pp and upper_95_pp delimit the central 95% credible interval
        for that difference. All differences are in percentage points.
        mc_standard_error is the Monte Carlo standard error of prob_increase.
    """
    """Compara posteriores independientes. La diferencia se expresa en puntos porcentuales."""
    if n_draws < 2:
        raise ValueError("Expected at least two Monte Carlo draws.")

    reference_draws = rng.beta(reference["alpha"], reference["beta"], n_draws)
    current_draws = rng.beta(current["alpha"], current["beta"], n_draws)
    differences = 100 * (current_draws - reference_draws)
    probability = float(np.mean(differences > 0))
    lower, upper = np.quantile(differences, [0.025, 0.975])
    difference = current["posterior_mean_pct"] - reference["posterior_mean_pct"]
    return {
        "prob_increase": probability,
        "difference_pp": difference,
        "lower_95_pp": lower,
        "upper_95_pp": upper,
        "mc_standard_error": sqrt(probability * (1 - probability) / n_draws),
    }
