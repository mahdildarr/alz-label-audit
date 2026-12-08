"""Robust CN norms, Jak/Bondi MCI classification and the reversion outcome.

Jak/Bondi (Jak et al., 2009; Bondi et al., 2014) actuarial criteria with six
tests in three domains. A test is impaired when its demographically adjusted z
is below -impaired_sd. A visit meets MCI criteria when any of these hold:

1. two impaired tests within the same domain;
2. at least one impaired test in each of the three domains;
3. FAQ above the cutoff (functional impairment).

Reversion = 1 when, at the chosen follow-up visit, the person is not demented
and meets none of the MCI rules. Dementia at follow-up gives 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labelaudit.config import Config
from labelaudit.io_adni import SUBJECT
from labelaudit.normative import NormativeModel, design_matrix, fit_normative

NORM_COVARIATES = ["age", "sex", "education"]
DAYS_PER_MONTH = 30.4375


def robust_cn_ids(visits: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Baseline-CN subjects with at least one follow-up diagnosis, all of them CN."""
    dxv = cfg.columns.dx_values
    cn = visits[visits["baseline_dx"] == cfg.cohort.groups[0]]
    fu = cn[cn["visit_code"].astype(str) != cfg.columns.baseline_visit_code]
    fu = fu.dropna(subset=["dx"])
    ok = fu.groupby(SUBJECT)["dx"].agg(lambda s: bool((s == dxv.cn).all()))
    return ok.index[ok].to_numpy()


def fit_test_norms(baseline_rows: pd.DataFrame, cfg: Config) -> dict[str, NormativeModel]:
    """Per test: OLS of score on age, sex, education in robust CN (baseline visits)."""
    norms = {}
    for t in cfg.columns.neuropsych.all_tests:
        sub = baseline_rows.dropna(subset=[t, *NORM_COVARIATES])
        norms[t] = fit_normative(sub, [t], NORM_COVARIATES)
    return norms


def z_scores(norms: dict[str, NormativeModel], visits: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Demographically adjusted z per test; sign flipped so that lower z is worse.

    ``visits`` must contain the age at the visit in column ``age``.
    """
    worse_high = set(cfg.columns.neuropsych.higher_is_worse)
    out = {}
    for t, m in norms.items():
        x = design_matrix(visits, m.covariates, m.levels)
        z = (visits[t].to_numpy(dtype=float) - x @ m.coefs[t]) / m.resid_sd[t]
        out[t] = -z if t in worse_high else z
    return pd.DataFrame(out, index=visits.index)


def classify_mci(z: pd.DataFrame, faq: pd.Series, cfg: Config) -> pd.DataFrame:
    """Apply the three Jak/Bondi rules. Missing z counts as not impaired."""
    jb = cfg.jak_bondi
    impaired = z.lt(-jb.impaired_sd)
    domains = cfg.columns.neuropsych.domains
    per_domain = pd.DataFrame({d: impaired[tests].sum(axis=1) for d, tests in domains.items()})
    out = pd.DataFrame(index=z.index)
    out["rule_two_in_domain"] = (per_domain >= 2).any(axis=1)
    out["rule_each_domain"] = (per_domain >= 1).all(axis=1)
    out["rule_faq"] = faq.astype(float).gt(jb.faq_cutoff)
    out["mci"] = out[["rule_two_in_domain", "rule_each_domain", "rule_faq"]].any(axis=1)
    return out


def followup_visits(baseline: pd.DataFrame, visits: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Earliest follow-up visit in the window with all six tests and FAQ present.

    Adds ``months`` (since the baseline clinical visit) and ``age`` at the visit.
    """
    c = cfg.columns
    lo, hi = cfg.followup.window_months
    ref = baseline[[SUBJECT, "visit_date", "age"]].rename(
        columns={"visit_date": "bl_date", "age": "bl_age"})
    v = visits.drop(columns=["age"]).merge(ref, on=SUBJECT, how="inner")
    v["months"] = (v["visit_date"] - v["bl_date"]).dt.days / DAYS_PER_MONTH
    v = v[(v["months"] >= lo) & (v["months"] <= hi)]
    v = v.dropna(subset=[*c.neuropsych.all_tests, c.faq])
    v = v.sort_values([SUBJECT, "months"]).drop_duplicates(SUBJECT, keep="first")
    v["age"] = v["bl_age"] + v["months"] / 12.0
    return v.reset_index(drop=True)


def reversion_outcome(baseline: pd.DataFrame, visits: pd.DataFrame, cfg: Config,
                      norms: dict[str, NormativeModel] | None = None) -> pd.DataFrame:
    """Reversion outcome for every subject in ``baseline``.

    Returns one row per subject with ``eligible`` (an eligible follow-up visit
    exists), ``reversion`` (1, 0 or NaN when not eligible), ``demented`` and the
    MCI rule columns. A missing follow-up diagnosis is treated as not demented,
    so the outcome then rests on the neuropsychological rules alone.
    """
    if norms is None:
        ids = robust_cn_ids(visits, cfg)
        bl_rows = baseline[baseline[SUBJECT].isin(ids)]
        norms = fit_test_norms(bl_rows, cfg)
    fu = followup_visits(baseline, visits, cfg)
    z = z_scores(norms, fu, cfg)
    rules = classify_mci(z, fu[cfg.columns.faq], cfg)
    fu = pd.concat([fu[[SUBJECT, "months", "dx"]], rules], axis=1)
    fu["demented"] = fu["dx"].eq(cfg.columns.dx_values.dementia)
    fu["reversion"] = (~fu["demented"] & ~fu["mci"]).astype(int)
    out = baseline[[SUBJECT]].merge(fu, on=SUBJECT, how="left")
    out["eligible"] = out["months"].notna()
    out.loc[~out["eligible"], "reversion"] = np.nan
    return out
