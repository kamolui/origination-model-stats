"""Bayesian decision tree for drift monitoring: retrain or keep.

The final decision a credit-risk team faces after the monitors fire is whether
to *retrain* the originiation model or *keep* it. Monitoring is implicit: it is
what turns the base rate of drift (the prior) into an updated posterior
``p = P(drift)`` from the observed alarm signal, and it is the reason that
posterior is available at all.

This module answers the two complementary questions:

1. **Retrain or keep (operational rule).** Given the posterior ``p``, in dollars:

   * keep the old model:  ``E[L | keep] = p * L_deg``,
   * retrain: ``E[L | retrain] = C_retrain + p * L_res``,

   where ``L_deg`` is the degradation loss if drift is left unaddressed,
   ``C_retrain`` the retraining cost, and ``L_res`` the residual loss that
   remains even after retraining. Retrain when
   ``p * (L_deg - L_res) > C_retrain``; the breakeven posterior is
   ``p* = C_retrain / (L_deg - L_res)``.

2. **Is monitoring worth it (expected value).** Compare deciding with the
   monitor's signal against deciding on the base rate alone. The signal is
   characterised by the detector's ``sensitivity`` and ``false_alarm_rate`` and
   updates the prior with Bayes' rule:

   * ``P(drift | alarm) = p * sensitivity / P(alarm)``,
   * ``P(drift | no alarm) = p * (1 - sensitivity) / P(no alarm)``.

Concrete example (the team's business case): if an undetected drift costs
``L_deg = $500,000`` and retraining costs ``C_retrain = $150,000`` (with no
residual), retrain whenever ``P(drift) > 0.30``. Detecting drift early and
retraining costs $150,000 instead of $500,000.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
import polars as pl

DEFAULT_LOSS_DEGRADATION = 500_000.0
DEFAULT_COST_RETRAIN = 150_000.0


@dataclass(frozen=True)
class RetrainInputs:
    """Parameters of the retrain-or-keep decision, in dollars."""

    p_drift: float
    """Posterior probability of degradation-relevant drift (from the monitor)."""

    loss_degradation: float = DEFAULT_LOSS_DEGRADATION
    """Loss if drift occurs and the model is kept (dollars)."""

    cost_retrain: float = DEFAULT_COST_RETRAIN
    """Cost of retraining / remediation (dollars)."""

    loss_residual: float = 0.0
    """Residual loss remaining after retraining (dollars)."""

    def __post_init__(self) -> None:
        if not isfinite(self.p_drift) or not 0.0 <= self.p_drift <= 1.0:
            raise ValueError("p_drift must be finite and in [0, 1].")
        for name in ("loss_degradation", "cost_retrain", "loss_residual"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.loss_residual > self.loss_degradation:
            raise ValueError("loss_residual cannot exceed loss_degradation.")


def expected_loss_keep(inp: RetrainInputs) -> float:
    """Expected loss of keeping the current model: p * L_deg."""
    return inp.p_drift * inp.loss_degradation


def expected_loss_retrain(inp: RetrainInputs) -> float:
    """Expected loss of retraining: C_retrain + p * L_res."""
    return inp.cost_retrain + inp.p_drift * inp.loss_residual


def recommend_retrain(inp: RetrainInputs) -> bool:
    """True when retraining is cheaper than keeping, in expectation."""
    return expected_loss_retrain(inp) < expected_loss_keep(inp)


def expected_saving(inp: RetrainInputs) -> float:
    """Money saved by retraining instead of keeping (negative if retrain loses)."""
    return expected_loss_keep(inp) - expected_loss_retrain(inp)


def breakeven_prior(
    loss_degradation: float = DEFAULT_LOSS_DEGRADATION,
    cost_retrain: float = DEFAULT_COST_RETRAIN,
    loss_residual: float = 0.0,
) -> float:
    """Posterior P(drift) above which retraining is cheaper than keeping.

    ``p* = cost_retrain / (loss_degradation - loss_residual)``. Returns ``inf``
    when retraining can never become worthwhile (residual equals degradation).
    """
    denominator = loss_degradation - loss_residual
    if denominator <= 0.0:
        return float("inf")
    return cost_retrain / denominator


def retrain_decision(inp: RetrainInputs) -> dict[str, float | bool]:
    """Evaluate the retrain-or-keep tree for one posterior.

    Returns the two expected losses, the recommended action and the saving.
    """
    return {
        "p_drift": inp.p_drift,
        "loss_keep": expected_loss_keep(inp),
        "loss_retrain": expected_loss_retrain(inp),
        "recommend_retrain": recommend_retrain(inp),
        "expected_saving": expected_saving(inp),
    }


def decision_curve(
    loss_degradation: float = DEFAULT_LOSS_DEGRADATION,
    cost_retrain: float = DEFAULT_COST_RETRAIN,
    loss_residual: float = 0.0,
    prior_grid: np.ndarray | None = None,
) -> pl.DataFrame:
    """Expected loss of keep vs retrain across a grid of posterior probabilities."""
    grid = (
        np.linspace(0.0, 1.0, 101)
        if prior_grid is None
        else np.asarray(prior_grid, dtype=float)
    )
    base = dict(
        loss_degradation=loss_degradation,
        cost_retrain=cost_retrain,
        loss_residual=loss_residual,
    )
    rows = []
    for p in grid:
        inp = RetrainInputs(p_drift=float(p), **base)
        rows.append(
            {
                "p_drift": float(p),
                "loss_keep": expected_loss_keep(inp),
                "loss_retrain": expected_loss_retrain(inp),
                "recommend_retrain": recommend_retrain(inp),
                "expected_saving": expected_saving(inp),
            }
        )
    return pl.DataFrame(rows)


def posterior_given_alarm(
    prior: float, sensitivity: float, false_alarm_rate: float
) -> float:
    """P(drift | alarm): the Bayes update of the prior by a positive signal."""
    alarm = prior * sensitivity + (1.0 - prior) * false_alarm_rate
    if alarm <= 0.0:
        return float("nan")
    return prior * sensitivity / alarm


def posterior_given_no_alarm(
    prior: float, sensitivity: float, false_alarm_rate: float
) -> float:
    """P(drift | no alarm): the Bayes update of the prior by a quiet signal."""
    no_alarm = prior * (1.0 - sensitivity) + (1.0 - prior) * (1.0 - false_alarm_rate)
    if no_alarm <= 0.0:
        return float("nan")
    return prior * (1.0 - sensitivity) / no_alarm


def _best_loss(p: float, inp_kwargs: dict[str, float]) -> float:
    inputs = RetrainInputs(p_drift=p, **inp_kwargs)
    return min(expected_loss_keep(inputs), expected_loss_retrain(inputs))


def degradation_loss(
    difference_pp: float,
    n_loans: int,
    avg_loan_amount: float,
    lgd_fraction: float = 0.5,
) -> dict[str, float]:
    """Data-grounded degradation loss from a default-rate increase.

    Parameters
    ----------
    difference_pp : float
        Expected increase in the default rate, in percentage points (e.g. the
        Beta-Binomial posterior mean difference vs the reference window).
    n_loans : int
        Number of loans originated over the monitoring horizon.
    avg_loan_amount : float
        Average principal amount per loan.
    lgd_fraction : float
        Loss-given-default as a fraction of the principal (assumption; the raw
        data has principal but no recovery rate).

    Returns
    -------
    dict[str, float]
        ``extra_defaults`` (the additional defaults attributable to drift),
        ``loss`` (dollars = extra_defaults * avg_loan_amount * lgd_fraction) and
        ``per_loan_loss`` so the value scales to any portfolio size.
    """
    if not isfinite(difference_pp):
        raise ValueError("difference_pp must be finite.")
    if n_loans < 0 or avg_loan_amount < 0.0 or not 0.0 <= lgd_fraction <= 1.0:
        raise ValueError("Expected non-negative n_loans/amount and LGD in [0, 1].")
    delta = max(0.0, difference_pp / 100.0)
    extra_defaults = delta * n_loans
    per_loan = delta * avg_loan_amount * lgd_fraction
    return {
        "difference_pp": difference_pp,
        "extra_defaults": extra_defaults,
        "loss": extra_defaults * avg_loan_amount * lgd_fraction,
        "per_loan_loss": per_loan,
    }


def monitor_value(
    prior: float,
    sensitivity: float,
    false_alarm_rate: float,
    loss_degradation: float = DEFAULT_LOSS_DEGRADATION,
    cost_retrain: float = DEFAULT_COST_RETRAIN,
    loss_residual: float = 0.0,
) -> dict[str, float]:
    """Expected value of running the monitor relative to deciding on the prior.

    Without the monitor you decide on the base rate ``prior`` alone. With the
    monitor you decide on the signal-conditional posterior (``P(drift|alarm)`` or
    ``P(drift|no alarm)``), which can only improve the expected loss.
    """
    kwargs = dict(
        loss_degradation=loss_degradation,
        cost_retrain=cost_retrain,
        loss_residual=loss_residual,
    )
    no_monitor = _best_loss(prior, kwargs)
    alarm_probability = prior * sensitivity + (1.0 - prior) * false_alarm_rate
    p_alarm = posterior_given_alarm(prior, sensitivity, false_alarm_rate)
    p_no_alarm = posterior_given_no_alarm(prior, sensitivity, false_alarm_rate)
    # Guard the p=0 / p=1 corners (Bayes update is degenerate there).
    loss_alarm = _best_loss(0.0 if np.isnan(p_alarm) else p_alarm, kwargs)
    loss_no_alarm = _best_loss(1.0 if np.isnan(p_no_alarm) else p_no_alarm, kwargs)
    monitor = alarm_probability * loss_alarm + (1.0 - alarm_probability) * loss_no_alarm
    return {
        "prior": prior,
        "sensitivity": sensitivity,
        "false_alarm_rate": false_alarm_rate,
        "expected_loss_no_monitor": no_monitor,
        "expected_loss_monitor": monitor,
        "expected_value_monitoring": no_monitor - monitor,
        "alarm_probability": alarm_probability,
        "posterior_given_alarm": float("nan") if np.isnan(p_alarm) else p_alarm,
        "posterior_given_no_alarm": float("nan") if np.isnan(p_no_alarm) else p_no_alarm,
    }


def portfolio_loss(
    loans: pl.DataFrame,
    difference_pp: float,
    lower_pp: float = float("nan"),
    upper_pp: float = float("nan"),
    lgd_fraction: float = 0.5,
) -> dict[str, float]:
    """Ground the degradation loss in the whole portfolio actually originated.

    Instead of an arbitrary business-case figure, the loss counts the total
    principal given to borrowers (``sum(loan_amnt)``). An expected default-rate
    increase of ``difference_pp`` percentage points adds::

        extra_defaults = (difference_pp / 100) * n_loans
        loss = extra_defaults * avg_loan_amount * lgd_fraction
             = (difference_pp / 100) * total_principal * lgd_fraction

    because ``avg_loan_amount * n_loans == total_principal``. The point estimate
    and the 95% credible-interval bounds of the difference are all converted, so
    the dollar range of the loss is reported alongside. ``loss_per_dollar_lent``
    is the fraction of every dollar lent that drift is expected to destroy, which
    scales the number to any future origination volume.

    ``lgd_fraction`` (loss given default) is an assumption: the data records the
    principal but no recovery rate.
    """
    if loans.height == 0:
        raise ValueError("Expected a non-empty loan frame.")
    if "loan_amnt" not in loans.columns:
        raise ValueError("Expected a loan_amnt column.")
    if not 0.0 <= lgd_fraction <= 1.0 or not np.isfinite(lgd_fraction):
        raise ValueError("lgd_fraction must be finite and in [0, 1].")

    n_loans = loans.height
    total_principal = float(loans["loan_amnt"].sum())
    avg_loan_amount = total_principal / n_loans

    def convert(pp: float) -> tuple[float, float, float]:
        if not np.isfinite(pp):
            return float("nan"), float("nan"), float("nan")
        delta = max(0.0, pp / 100.0)
        extra_defaults = delta * n_loans
        loss = extra_defaults * avg_loan_amount * lgd_fraction
        return delta, extra_defaults, loss

    _, extra_defaults, loss = convert(difference_pp)
    _, extra_defaults_lower, loss_lower = convert(lower_pp)
    _, extra_defaults_upper, loss_upper = convert(upper_pp)
    return {
        "n_loans": n_loans,
        "total_principal": total_principal,
        "avg_loan_amount": avg_loan_amount,
        "difference_pp": difference_pp,
        "extra_defaults": extra_defaults,
        "extra_defaults_lower": extra_defaults_lower,
        "extra_defaults_upper": extra_defaults_upper,
        "loss": loss,
        "loss_lower": loss_lower,
        "loss_upper": loss_upper,
        "loss_per_dollar_lent": max(0.0, difference_pp / 100.0) * lgd_fraction,
    }


def alarm_probability(
    prior: float, sensitivity: float, false_alarm_rate: float
) -> float:
    """Probability the monitor raises an alarm: p*sensitivity + (1-p)*FAR."""
    return prior * sensitivity + (1.0 - prior) * false_alarm_rate


def monitor_evaluation(
    prior: float,
    sensitivity: float,
    false_alarm_rate: float,
    loss_degradation: float,
    cost_monitor: float = 0.0,
    cost_response: float = 0.0,
    residual_fraction: float = 0.0,
) -> dict[str, float]:
    """Complete monitor-vs-no-monitor Bayesian decision tree, in dollars.

    This is the final "what happens if we monitor or not" analysis.

    * States: degradation-relevant drift occurs with probability ``prior``.
    * Actions: respond (retrain/remediate) or do nothing (keep the model).
    * Losses:
        - do nothing under drift: ``loss_degradation`` ``L``;
        - respond under drift: ``cost_response + residual_fraction * L`` (the
          response costs money and removes most, but not all, of the loss);
        - respond under no drift: ``cost_response`` (a wasted intervention);
        - the monitor has a fixed ``cost_monitor``.

    The three policies fold the tree:

    1. **Not monitor**: without a signal you keep the deployed model and eat the
       full degradation loss when drift hits: ``E[L] = prior * L``.
    2. **Monitor**: pay ``cost_monitor``, observe the alarm, respond only on
       alarm and do nothing otherwise, so the expected loss combines the
       signal-conditional branches with ``P(alarm)``.
    3. **Perfect information** (the lower bound): respond exactly when drift
       occurs and never otherwise: ``E[L] = prior * (cost_response + residual*L)``.

    Returns the expected loss of each policy, the expected value of monitoring
    (``loss_not_monitor - loss_monitor``), the expected value of perfect
    information, the efficiency of the monitor ``EV/EVPI``, the breakeven
    posterior above which responding pays, and a ``recommend_monitor`` flag.
    """
    if not 0.0 <= prior <= 1.0 or not 0.0 <= sensitivity <= 1.0 or not 0.0 <= false_alarm_rate <= 1.0:
        raise ValueError("prior, sensitivity and false_alarm_rate must be in [0, 1].")
    if loss_degradation < 0.0 or cost_monitor < 0.0 or cost_response < 0.0:
        raise ValueError("Loss/cost arguments must be non-negative.")
    if not 0.0 <= residual_fraction <= 1.0:
        raise ValueError("residual_fraction must be in [0, 1].")

    loss = loss_degradation
    a = alarm_probability(prior, sensitivity, false_alarm_rate)
    respond_if_drift = cost_response + residual_fraction * loss

    if a > 0.0:
        p_alarm = posterior_given_alarm(prior, sensitivity, false_alarm_rate)
        loss_alarm = cost_response + p_alarm * residual_fraction * loss
    else:
        p_alarm, loss_alarm = float("nan"), 0.0
    if a < 1.0:
        p_no_alarm = posterior_given_no_alarm(prior, sensitivity, false_alarm_rate)
        loss_no_alarm = p_no_alarm * loss
    else:
        p_no_alarm, loss_no_alarm = float("nan"), 0.0

    loss_not_monitor = prior * loss
    loss_monitor = cost_monitor + a * loss_alarm + (1.0 - a) * loss_no_alarm
    loss_perfect = prior * min(loss, respond_if_drift)
    ev_monitor = loss_not_monitor - loss_monitor
    evpi = loss_not_monitor - loss_perfect
    efficiency = ev_monitor / evpi if evpi > 0.0 else float("nan")

    return {
        "prior": prior,
        "sensitivity": sensitivity,
        "false_alarm_rate": false_alarm_rate,
        "loss_degradation": loss,
        "cost_monitor": cost_monitor,
        "cost_response": cost_response,
        "residual_fraction": residual_fraction,
        "alarm_probability": a,
        "posterior_given_alarm": p_alarm,
        "posterior_given_no_alarm": p_no_alarm,
        "expected_loss_not_monitor": loss_not_monitor,
        "expected_loss_monitor": loss_monitor,
        "expected_loss_perfect": loss_perfect,
        "expected_value_monitoring": ev_monitor,
        "expected_value_perfect_information": evpi,
        "efficiency": efficiency,
        "breakeven_prior": breakeven_prior(loss, cost_response, residual_fraction * loss),
        "recommend_monitor": loss_monitor < loss_not_monitor,
    }


def monitor_cost_sensitivity(
    prior: float,
    sensitivity: float,
    false_alarm_rate: float,
    loss_degradation: float,
    response_fractions: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3),
    monitor_fractions: Sequence[float] = (0.0, 0.005, 0.01, 0.05),
    residual_fraction: float = 0.15,
) -> pl.DataFrame:
    """Sweep the monitor decision over response and monitoring cost fractions.

    Costs are entered as fractions of ``loss_degradation`` so the table is
    scale-free and reads directly onto any data-grounded dollar loss.
    """
    rows: list[dict[str, float]] = []
    for response_fraction in response_fractions:
        for monitor_fraction in monitor_fractions:
            result = monitor_evaluation(
                prior=prior,
                sensitivity=sensitivity,
                false_alarm_rate=false_alarm_rate,
                loss_degradation=loss_degradation,
                cost_monitor=monitor_fraction * loss_degradation,
                cost_response=response_fraction * loss_degradation,
                residual_fraction=residual_fraction,
            )
            rows.append(
                {
                    "response_fraction": float(response_fraction),
                    "monitor_fraction": float(monitor_fraction),
                    "expected_loss_monitor": result["expected_loss_monitor"],
                    "expected_loss_not_monitor": result["expected_loss_not_monitor"],
                    "expected_value_monitoring": result["expected_value_monitoring"],
                    "efficiency": result["efficiency"],
                    "break_even_prior": result["breakeven_prior"],
                    "recommend_monitor": float(result["recommend_monitor"]),
                }
            )
    return pl.DataFrame(rows)
