"""Statistical helpers: paired DeLong test, Firth logistic regression, Wilson CI, bootstrap."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit


def _midrank(x: np.ndarray) -> np.ndarray:
    """Midranks (1-based), ties receive the average rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _fast_delong(preds: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast DeLong (Sun and Xu, 2014).

    Args:
        preds: array (k, m + n) of scores; the first m columns are positives.
        m: number of positives.

    Returns:
        AUCs (k,) and their covariance matrix (k, k).
    """
    n = preds.shape[1] - m
    k = preds.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


@dataclass
class DelongResult:
    auc_a: float
    auc_b: float
    diff: float  # auc_a - auc_b
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    auc_a_ci: tuple[float, float]
    auc_b_ci: tuple[float, float]


def delong_paired(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                  alpha: float = 0.05) -> DelongResult:
    """Paired DeLong comparison of two AUCs computed on the same samples."""
    y = np.asarray(y).astype(int)
    order = np.r_[np.flatnonzero(y == 1), np.flatnonzero(y == 0)]
    m = int((y == 1).sum())
    preds = np.vstack([np.asarray(p_a, float)[order], np.asarray(p_b, float)[order]])
    aucs, cov = _fast_delong(preds, m)
    zc = stats.norm.ppf(1 - alpha / 2)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var, 0.0)))
    diff = float(aucs[0] - aucs[1])
    p = float(2 * stats.norm.sf(abs(diff) / se)) if se > 0 else float("nan")
    se_a, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    return DelongResult(
        auc_a=float(aucs[0]), auc_b=float(aucs[1]), diff=diff, se=se,
        ci_low=diff - zc * se, ci_high=diff + zc * se, p_value=p,
        auc_a_ci=(float(aucs[0] - zc * se_a), float(aucs[0] + zc * se_a)),
        auc_b_ci=(float(aucs[1] - zc * se_b), float(aucs[1] + zc * se_b)),
    )


@dataclass
class FirthResult:
    coef: np.ndarray
    se: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    p_value: np.ndarray
    converged: bool
    names: list[str]

    def odds_ratios(self) -> pd.DataFrame:
        return pd.DataFrame({
            "term": self.names, "coef": self.coef, "or": np.exp(self.coef),
            "or_ci_low": np.exp(self.ci_low), "or_ci_high": np.exp(self.ci_high),
            "p": self.p_value,
        })


def _penalized_loglik(x: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    p = np.clip(expit(x @ beta), 1e-12, 1 - 1e-12)
    w = p * (1 - p)
    _, logdet = np.linalg.slogdet(x.T @ (w[:, None] * x))
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * logdet)


def firth_logit(x: np.ndarray, y: np.ndarray, names: list[str] | None = None,
                add_intercept: bool = True, max_iter: int = 200, tol: float = 1e-8,
                alpha: float = 0.05) -> FirthResult:
    """Firth penalised logistic regression (Firth, 1993; Heinze and Schemper, 2002).

    Newton-Raphson on the modified score U* = X'(y - p + h (1/2 - p)), where h
    is the diagonal of the hat matrix W^1/2 X (X'WX)^-1 X' W^1/2, with step
    halving on the penalised log-likelihood. Confidence intervals are Wald
    intervals from (X'WX)^-1 at convergence (no profile likelihood).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(y, dtype=float)
    if add_intercept:
        x = np.column_stack([np.ones(len(y)), x])
    names = names or [f"x{i}" for i in range(x.shape[1])]
    if add_intercept and len(names) == x.shape[1] - 1:
        names = ["const", *names]
    beta = np.zeros(x.shape[1])
    converged = False
    ll = _penalized_loglik(x, y, beta)
    for _ in range(max_iter):
        p = expit(x @ beta)
        w = p * (1 - p)
        info_inv = np.linalg.pinv(x.T @ (w[:, None] * x))
        h = w * np.einsum("ij,jk,ik->i", x, info_inv, x)
        step = info_inv @ (x.T @ (y - p + h * (0.5 - p)))
        for _half in range(30):
            new = beta + step
            new_ll = _penalized_loglik(x, y, new)
            if new_ll >= ll - 1e-12:
                break
            step = step / 2
        beta, ll = new, new_ll
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    p = expit(x @ beta)
    w = p * (1 - p)
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ (w[:, None] * x))))
    zc = stats.norm.ppf(1 - alpha / 2)
    return FirthResult(coef=beta, se=se, ci_low=beta - zc * se, ci_high=beta + zc * se,
                       p_value=2 * stats.norm.sf(np.abs(beta / se)), converged=converged,
                       names=names)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def bootstrap_ci(fn: Callable[[pd.DataFrame | np.ndarray], float],
                 data: pd.DataFrame | np.ndarray, n: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Nonparametric row bootstrap with percentile interval.

    Returns:
        (estimate on the full data, lower, upper). Replicates where ``fn``
        returns NaN (for example an empty subgroup) are ignored.
    """
    rng = np.random.default_rng(seed)
    m = len(data)
    est = float(fn(data))
    reps = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, m, m)
        sample = data.iloc[idx] if isinstance(data, pd.DataFrame) else data[idx]
        reps[b] = fn(sample)
    lo, hi = np.nanpercentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi)
