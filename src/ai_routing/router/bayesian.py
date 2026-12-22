from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

_TINY = 1e-30
_EPS = 1e-12
_MAX_ITER = 200


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def beta_cdf(x: float, alpha: float, beta: float) -> float:
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(alpha + beta)
        - math.lgamma(alpha)
        - math.lgamma(beta)
        + alpha * math.log(x)
        + beta * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (alpha + 1.0) / (alpha + beta + 2.0):
        return _clamp(bt * _betacf(alpha, beta, x) / alpha, 0.0, 1.0)
    return _clamp(1.0 - bt * _betacf(beta, alpha, 1.0 - x) / beta, 0.0, 1.0)


def beta_quantile(p: float, alpha: float, beta: float, *, tol: float = 1e-9, max_iter: int = 80) -> float:
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if beta_cdf(mid, alpha, beta) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class PosteriorEstimate:
    mean: float
    alpha: float
    beta: float
    lcb_95: float
    ucb_95: float
    effective_samples: float
    p_above_floor: float
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "alpha": self.alpha,
            "beta": self.beta,
            "lcb_95": self.lcb_95,
            "ucb_95": self.ucb_95,
            "effective_samples": self.effective_samples,
            "p_above_floor": self.p_above_floor,
            "certified": self.certified,
        }


def hierarchical_beta_posterior(
    *,
    segment_prior_mean: float,
    effort_adjustment: float = 0.0,
    family_successes: float = 0.0,
    family_failures: float = 0.0,
    candidate_successes: float = 0.0,
    candidate_failures: float = 0.0,
    kappa_family: float = 6.0,
    kappa_cell: float = 10.0,
    q_min: float = 0.75,
    confidence: float = 0.95,
    min_samples: int = 5,
) -> PosteriorEstimate:
    if kappa_family <= 0.0 or kappa_cell <= 0.0:
        raise ValueError("kappa_family and kappa_cell must be positive")
    if family_successes < 0.0 or family_failures < 0.0 or candidate_successes < 0.0 or candidate_failures < 0.0:
        raise ValueError("success and failure counts must be non-negative")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1")

    mu_base = _clamp(segment_prior_mean + effort_adjustment, 0.05, 0.96)
    fam_n = family_successes + family_failures
    mu_family = _clamp((kappa_family * mu_base + family_successes) / (kappa_family + fam_n), 0.02, 0.98)

    alpha = kappa_cell * mu_family + candidate_successes
    beta = kappa_cell * (1.0 - mu_family) + candidate_failures
    total = alpha + beta
    mean = alpha / total
    lcb = beta_quantile(1.0 - confidence, alpha, beta)
    ucb = beta_quantile(confidence, alpha, beta)
    p_above = _clamp(1.0 - beta_cdf(_clamp(q_min, 0.0, 1.0), alpha, beta), 0.0, 1.0)
    obs_n = candidate_successes + candidate_failures
    certified = p_above >= confidence and obs_n >= max(2, min_samples)
    return PosteriorEstimate(
        mean=round(mean, 6),
        alpha=round(alpha, 6),
        beta=round(beta, 6),
        lcb_95=round(lcb, 6),
        ucb_95=round(ucb, 6),
        effective_samples=round(total, 6),
        p_above_floor=round(p_above, 6),
        certified=certified,
    )
