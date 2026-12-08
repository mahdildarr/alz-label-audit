"""Tests for DeLong, Firth, Wilson and bootstrap helpers."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from labelaudit.stats import bootstrap_ci, delong_paired, firth_logit, wilson_ci


def test_delong_hand_example():
    # AUC_a = 3/4; placements give var(AUC_a) = 0.125/2 + 0.125/2 = 0.125.
    # AUC_b = 1 with zero variance, so SE(diff) = sqrt(0.125).
    y = np.array([1, 1, 0, 0])
    a = np.array([0.9, 0.4, 0.6, 0.1])
    b = np.array([0.8, 0.7, 0.3, 0.2])
    r = delong_paired(y, a, b)
    assert r.auc_a == pytest.approx(0.75)
    assert r.auc_b == pytest.approx(1.0)
    assert r.diff == pytest.approx(-0.25)
    assert r.se == pytest.approx(np.sqrt(0.125))


def _brute_delong_var(y, a, b):
    """O(m n) structural-component DeLong variance of AUC_a - AUC_b."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def psi(s):
        d = s[pos][:, None] - s[neg][None, :]
        return (d > 0) + 0.5 * (d == 0)

    pa, pb = psi(a), psi(b)
    v10 = np.vstack([pa.mean(1), pb.mean(1)])
    v01 = np.vstack([pa.mean(0), pb.mean(0)])
    cov = np.cov(v10) / len(pos) + np.cov(v01) / len(neg)
    return cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]


def test_delong_matches_bruteforce_and_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 120)
    a = y + rng.normal(0, 1, 120)
    b = np.round(y * 0.5 + rng.normal(0, 1, 120), 1)  # with ties
    r = delong_paired(y, a, b)
    assert r.auc_a == pytest.approx(roc_auc_score(y, a))
    assert r.auc_b == pytest.approx(roc_auc_score(y, b))
    assert r.se**2 == pytest.approx(_brute_delong_var(y, a, b))


def test_firth_on_separated_data():
    x = np.array([-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    diverged = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0, maxiter=100)
            diverged = abs(fit.params[1]) > 10 or not np.isfinite(fit.params[1])
        except Exception:
            diverged = True
    assert diverged
    res = firth_logit(x, y, names=["x"])
    assert res.converged
    assert np.all(np.isfinite(res.coef)) and np.all(np.isfinite(res.se))
    assert 0 < res.coef[1] < 10
    assert res.ci_low[1] < res.coef[1] < res.ci_high[1]


def test_firth_close_to_mle_in_large_sample():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 2))
    y = rng.random(4000) < 1 / (1 + np.exp(-(0.3 + x @ np.array([0.8, -0.5]))))
    mle = sm.Logit(y.astype(float), sm.add_constant(x)).fit(disp=0).params
    firth = firth_logit(x, y).coef
    assert np.allclose(mle, firth, atol=0.02)


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    assert np.isnan(wilson_ci(0, 0)[0])


def test_bootstrap_ci_covers_mean():
    data = pd.DataFrame({"v": np.random.default_rng(2).normal(5, 1, 400)})
    est, lo, hi = bootstrap_ci(lambda d: d["v"].mean(), data, n=500, seed=3)
    assert lo < est < hi
    assert lo < 5 < hi
