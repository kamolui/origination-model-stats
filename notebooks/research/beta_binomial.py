"""Estimación de tasas mensuales y comparación entre ventanas disjuntas."""

from math import isfinite, sqrt
from numbers import Integral

import numpy as np
from scipy.stats import beta


def posterior_ventana(k: int, n: int, a: float = 1, b: float = 1) -> dict[str, float]:
    """Actualiza Beta(a,b) con k incumplidos entre n créditos con resultado conocido."""
    if not isinstance(k, Integral) or not isinstance(n, Integral) or not 0 <= k <= n or n == 0:
        raise ValueError("Se requieren conteos enteros con n > 0 y 0 <= k <= n.")
    if not all(isfinite(x) and x > 0 for x in (a, b)):
        raise ValueError("Los parámetros de la prior deben ser positivos y finitos.")
    alfa, beta_post = a + k, b + n - k
    li, ls = beta.ppf([0.025, 0.975], alfa, beta_post)
    return dict(alfa=alfa, beta=beta_post, media_pct=100 * alfa / (alfa + beta_post),
                li95_pct=100 * li, ls95_pct=100 * ls)


def comparar_ventanas(referencia: dict[str, float], actual: dict[str, float],
                      rng: np.random.Generator, muestras: int = 100_000) -> dict[str, float]:
    """Compara posteriores independientes. La diferencia se expresa en puntos porcentuales."""
    if muestras < 2:
        raise ValueError("Se requieren al menos dos simulaciones.")
    anterior = rng.beta(referencia["alfa"], referencia["beta"], muestras)
    posterior = rng.beta(actual["alfa"], actual["beta"], muestras)
    diferencia = 100 * (posterior - anterior)
    p = float(np.mean(diferencia > 0))
    li, ls = np.quantile(diferencia, [0.025, 0.975])
    return dict(prob_aumento=p, diferencia_pp=actual["media_pct"] - referencia["media_pct"],
                li95_pp=li, ls95_pp=ls, error_mc_prob=sqrt(p * (1 - p) / muestras))
