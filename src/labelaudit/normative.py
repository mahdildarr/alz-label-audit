"""Normative modelling of regional volumes in CN and W-score computation.

For each region an OLS model ``volume ~ age + sex + icv + manufacturer`` is
fitted on CN only. The W-score is (observed - predicted) / residual SD, so a
CN person is expected to have W ~ N(0, 1) and atrophy shows as negative W.

CN W-scores are always out-of-sample: CN used for fitting get cross-fitted W
(K folds), a held-out validation CN subset is never used for fitting, and all
non-CN people get W from the model fitted on every fitting CN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, train_test_split

from labelaudit.config import Config
from labelaudit.io_adni import LABEL

CATEGORICAL = {"sex", "manufacturer"}


@dataclass
class NormativeModel:
    """Fitted coefficients and residual SD per region."""

    covariates: list[str]
    levels: dict[str, list[str]]
    coefs: dict[str, np.ndarray]
    resid_sd: dict[str, float]


def design_matrix(df: pd.DataFrame, covariates: list[str],
                  levels: dict[str, list[str]]) -> np.ndarray:
    """Intercept, continuous covariates and treatment-coded categorical covariates.

    Categories unseen at fit time get all-zero dummies (the reference level).
    """
    cols = [np.ones(len(df))]
    for cov in covariates:
        if cov in CATEGORICAL:
            vals = df[cov].astype(str).to_numpy()
            cols += [(vals == lev).astype(float) for lev in levels[cov][1:]]
        else:
            cols.append(df[cov].to_numpy(dtype=float))
    return np.column_stack(cols)


def fit_normative(df: pd.DataFrame, regions: list[str], covariates: list[str]) -> NormativeModel:
    """Fit one OLS model per region on the rows of ``df`` (CN only)."""
    levels = {c: sorted(df[c].astype(str).unique()) for c in covariates if c in CATEGORICAL}
    x = design_matrix(df, covariates, levels)
    coefs, sds = {}, {}
    for r in regions:
        y = df[r].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        dof = max(len(y) - np.linalg.matrix_rank(x), 1)
        coefs[r] = beta
        sds[r] = float(np.sqrt(resid @ resid / dof))
    return NormativeModel(covariates=list(covariates), levels=levels, coefs=coefs, resid_sd=sds)


def w_scores(model: NormativeModel, df: pd.DataFrame) -> pd.DataFrame:
    """W-scores for every row of ``df`` and every region in ``model``."""
    x = design_matrix(df, model.covariates, model.levels)
    out = {r: (df[r].to_numpy(dtype=float) - x @ b) / model.resid_sd[r]
           for r, b in model.coefs.items()}
    return pd.DataFrame(out, index=df.index)


def cross_fit_w(
    df: pd.DataFrame, is_ref: np.ndarray, regions: list[str], covariates: list[str],
    folds: int, seed: int,
) -> tuple[pd.DataFrame, NormativeModel]:
    """Out-of-fold W for reference (CN) rows; full-fit W for all other rows.

    Returns:
        The W-score frame (same index as ``df``) and the model fitted on all
        reference rows.
    """
    is_ref = np.asarray(is_ref, dtype=bool)
    ref = df[is_ref]
    full = fit_normative(ref, regions, covariates)
    w = w_scores(full, df)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(ref):
        m = fit_normative(ref.iloc[train_idx], regions, covariates)
        w.loc[ref.index[test_idx]] = w_scores(m, ref.iloc[test_idx]).to_numpy()
    return w, full


@dataclass
class NormativeResult:
    """W-scores, the role of each row, and the full model."""

    w: pd.DataFrame
    role: pd.Series  # "fit_cn", "validation_cn" or "other"
    model: NormativeModel


def compute_w(df: pd.DataFrame, cfg: Config, validation_fraction: float | None = None,
              seed: int | None = None) -> NormativeResult:
    """Compute W-scores for all rows with a held-out CN validation subset.

    Args:
        df: baseline table with covariates, regions and the binary label.
        cfg: configuration.
        validation_fraction: share of CN held out from fitting. Defaults to
            ``cfg.normative.validation_cn_fraction``; pass 0 to use all CN.
        seed: random seed (defaults to ``cfg.seed``).
    """
    seed = cfg.seed if seed is None else seed
    frac = validation_fraction
    if frac is None:
        frac = cfg.normative.validation_cn_fraction
    regions = cfg.columns.regions.all
    covs = cfg.normative.covariates
    role = pd.Series("other", index=df.index)
    cn_idx = df.index[df[LABEL] == 0]
    if frac > 0:
        strat = df.loc[cn_idx, "manufacturer"].astype(str)
        strat = strat if strat.value_counts().min() >= 2 else None
        fit_idx, val_idx = train_test_split(cn_idx, test_size=frac, random_state=seed,
                                            stratify=strat)
        role.loc[val_idx] = "validation_cn"
    else:
        fit_idx = cn_idx
    role.loc[fit_idx] = "fit_cn"
    is_fit = role.eq("fit_cn").to_numpy()
    w, model = cross_fit_w(df, is_fit, regions, covs, cfg.normative.cn_cross_fit_folds, seed)
    return NormativeResult(w=w, role=role, model=model)


def _check_rows(w: pd.DataFrame, age: pd.Series, group: str) -> list[dict]:
    rows = []
    for r in w.columns:
        vals = w[r].to_numpy()
        n = len(vals)
        mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if n > 1 else np.nan
        if n > 2:
            rr, p = stats.pearsonr(vals, age.to_numpy(dtype=float))
        else:
            rr, p = np.nan, np.nan
        half = 1.96 * sd / np.sqrt(n) if n > 1 else np.nan
        rows.append({
            "group": group, "region": r, "n": n, "mean_w": mean,
            "mean_ci_low": mean - half, "mean_ci_high": mean + half, "sd_w": sd,
            "r_age": float(rr), "p_age": float(p),
            "mean_ok": abs(mean) <= 0.1, "sd_ok": abs(sd - 1) <= 0.1,
            "age_ok": bool(p >= 0.05) if np.isfinite(p) else False,
        })
    return rows


def calibration_check(df: pd.DataFrame, res: NormativeResult) -> pd.DataFrame:
    """Mean, SD and correlation with age of W in held-out CN, overall and per manufacturer.

    Targets: mean 0 +/- 0.1, SD 1 +/- 0.1, r(W, age) not significant (p >= 0.05).
    """
    val = res.role.eq("validation_cn")
    w, sub = res.w[val], df[val]
    rows = _check_rows(w, sub["age"], "all")
    for manu, idx in sub.groupby("manufacturer").groups.items():
        rows += _check_rows(w.loc[idx], sub.loc[idx, "age"], f"manufacturer={manu}")
    return pd.DataFrame(rows)
