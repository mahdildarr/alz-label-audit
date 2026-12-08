"""H1, H2 and H3 analyses.

H1: double-confirmed flagged EMCI revert to normal more often than unflagged
    EMCI (adjusted OR > 1).
H2: the reversion rate among double-confirmed people (a PPV proxy) is higher
    than among people flagged by either criterion alone.
H3: the weighted model M3 is non-inferior to the unweighted model M0 in test
    AUC: lower 95% CI bound of (AUC_M3 - AUC_M0) above the margin.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from labelaudit.config import Config
from labelaudit.criteria import Criterion1Result, criterion1
from labelaudit.io_adni import LABEL, SUBJECT
from labelaudit.jak_bondi import reversion_outcome
from labelaudit.normative import NormativeResult, compute_w, w_scores
from labelaudit.qc import CohortData
from labelaudit.stats import bootstrap_ci, delong_paired, firth_logit, wilson_ci
from labelaudit.weights import MODELS, AuditResult, audit_labels

FLAG_SETS = {"crit1": "Criterion 1 (any)", "crit2": "Criterion 2 (any)",
             "double": "Double confirmation"}


# ---------------------------------------------------------------- main audit

@dataclass
class MainAudit:
    """Full-cohort normative model, criteria, weights and outcome."""

    table: pd.DataFrame  # baseline + W + flags + weights + outcome (subject level)
    normative: NormativeResult
    crit1: Criterion1Result
    audit: AuditResult


def run_main_audit(cohort: CohortData, cfg: Config) -> MainAudit:
    """Normative W, both criteria (out-of-fold), weights and reversion outcome."""
    base = cohort.baseline
    norm = compute_w(base, cfg)
    y = base[LABEL].to_numpy()
    c1 = criterion1(norm.w, y, cfg)
    audit = audit_labels(norm.w, y, cfg, crit1_result=c1)
    outcome = reversion_outcome(base, cohort.visits, cfg)
    table = base.copy()
    for r in norm.w.columns:
        table[f"w_{r}"] = norm.w[r]
    table["normative_role"] = norm.role
    table["crit1"], table["crit2"], table["double"] = audit.crit1, audit.crit2, audit.double
    table["own_prob"] = audit.own_prob
    for m in MODELS:
        table[f"weight_{m}"] = audit.weights[m]
    table = table.merge(outcome[[SUBJECT, "eligible", "reversion", "months", "demented"]],
                        on=SUBJECT, how="left")
    return MainAudit(table=table, normative=norm, crit1=c1, audit=audit)


def outcome_sample(table: pd.DataFrame) -> pd.DataFrame:
    """EMCI-labelled people with an eligible follow-up visit (H1/H2 sample)."""
    return table[(table[LABEL] == 1) & table["eligible"].fillna(False).astype(bool)].copy()


# ---------------------------------------------------------------------- H1

@dataclass
class H1Result:
    rates: pd.DataFrame
    method: str
    odds_ratio: float
    or_ci: tuple[float, float]
    p_value: float
    fisher_or: float
    fisher_p: float
    min_events: int
    covariates: list[str] = field(default_factory=list)
    note: str = ""


def _rate_row(name: str, y: np.ndarray) -> dict:
    k, n = int(np.nansum(y)), int(len(y))
    lo, hi = wilson_ci(k, n)
    return {"group": name, "n": n, "reverted": k, "rate": k / n if n else np.nan,
            "ci_low": lo, "ci_high": hi}


def _h1_design(df: pd.DataFrame, flag_col: str) -> tuple[np.ndarray, list[str]]:
    sex_levels = sorted(df["sex"].astype(str).unique())
    cols = {"flag": df[flag_col].astype(float).to_numpy(),
            "age": df["age"].to_numpy(dtype=float)}
    for lev in sex_levels[1:]:
        cols[f"sex[{lev}]"] = (df["sex"].astype(str) == lev).astype(float).to_numpy()
    cols["education"] = df["education"].to_numpy(dtype=float)
    names = list(cols)
    return np.column_stack(list(cols.values())), names


def h1(sample: pd.DataFrame, cfg: Config, flag_col: str = "double") -> H1Result:
    """Reversion ~ flag + age + sex + education among EMCI with an outcome."""
    y = sample["reversion"].to_numpy(dtype=float)
    flag = sample[flag_col].to_numpy(dtype=bool)
    rates = pd.DataFrame([_rate_row("Flagged", y[flag]), _rate_row("Unflagged", y[~flag])])
    table = [[int(y[flag].sum()), int((1 - y[flag]).sum())],
             [int(y[~flag].sum()), int((1 - y[~flag]).sum())]]
    fisher_or, fisher_p = sps.fisher_exact(table)
    min_events = int(rates["reverted"].min())
    x, names = _h1_design(sample, flag_col)
    method, note = "logistic", ""
    coef = ci = p = None
    if min_events >= cfg.firth_if_events_below and flag.any() and (~flag).any():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0, maxiter=200)
            coef, (lo, hi), p = fit.params[1], fit.conf_int()[1], fit.pvalues[1]
            ci = (lo, hi)
        except Exception as exc:  # separation or non-convergence
            note = f"Ordinary logistic regression failed ({type(exc).__name__}); Firth used."
    else:
        note = (f"Fewer than {cfg.firth_if_events_below} reverted events in a group; "
                "Firth penalised regression used and Fisher's exact test reported.")
    if coef is None:
        if not (flag.any() and (~flag).any()):
            return H1Result(rates, "not estimable", np.nan, (np.nan, np.nan), np.nan,
                            float(fisher_or), float(fisher_p), min_events, names,
                            "No flagged or no unflagged people.")
        method = "firth"
        res = firth_logit(x, y, names=names)
        coef, ci, p = res.coef[1], (res.ci_low[1], res.ci_high[1]), res.p_value[1]
    return H1Result(rates=rates, method=method, odds_ratio=float(np.exp(coef)),
                    or_ci=(float(np.exp(ci[0])), float(np.exp(ci[1]))), p_value=float(p),
                    fisher_or=float(fisher_or), fisher_p=float(fisher_p),
                    min_events=min_events, covariates=names, note=note)


# ---------------------------------------------------------------------- H2

def _rate(y: np.ndarray, f: np.ndarray) -> float:
    return float(y[f].mean()) if f.any() else np.nan


def h2(sample: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reversion rate (PPV proxy) per flag set and double-minus-single differences."""
    y = sample["reversion"].to_numpy(dtype=float)
    c1 = sample["crit1"].to_numpy(bool)
    c2 = sample["crit2"].to_numpy(bool)
    dbl = sample["double"].to_numpy(bool)
    sets = {
        "Criterion 1 (any)": c1, "Criterion 2 (any)": c2, "Double confirmation": dbl,
        "Criterion 1 only (not criterion 2)": c1 & ~c2,
        "Criterion 2 only (not criterion 1)": c2 & ~c1,
        "Not flagged by either": ~c1 & ~c2,
    }
    rates = pd.DataFrame([_rate_row(name, y[f]) for name, f in sets.items()])
    data = np.column_stack([y, c1, c2, dbl])
    diffs = []
    for name, col in (("Double - criterion 1 (any)", 1), ("Double - criterion 2 (any)", 2)):
        def fn(d: np.ndarray, col: int = col) -> float:
            return _rate(d[:, 0], d[:, 3].astype(bool)) - _rate(d[:, 0], d[:, col].astype(bool))
        est, lo, hi = bootstrap_ci(fn, data, n=cfg.bootstrap.n, seed=cfg.seed)
        diffs.append({"comparison": name, "difference": est, "ci_low": lo, "ci_high": hi})
    return rates, pd.DataFrame(diffs)


def true_precision(table: pd.DataFrame) -> pd.DataFrame | None:
    """Synthetic only: share of truly CN people among flagged EMCI per flag set."""
    if "true_label" not in table.columns:
        return None
    emci = table[table[LABEL] == 1]
    truly_cn = (emci["true_label"] == "CN").to_numpy()
    rows = [_rate_row("All EMCI-labelled (base rate)", truly_cn)]
    for col, name in FLAG_SETS.items():
        rows.append(_rate_row(name, truly_cn[emci[col].to_numpy(bool)]))
    out = pd.DataFrame(rows).rename(columns={"reverted": "truly_cn", "rate": "precision"})
    return out


# ---------------------------------------------------------------------- H3

def h3_split(baseline: pd.DataFrame, cfg: Config) -> tuple[pd.Index, pd.Index]:
    """Subject-level stratified train/test split (one row per subject)."""
    if not baseline[SUBJECT].is_unique:
        raise ValueError("H3 split needs one row per subject")
    tr, te = train_test_split(baseline.index, test_size=cfg.h3.test_fraction,
                              stratify=baseline[LABEL], random_state=cfg.seed)
    return pd.Index(tr), pd.Index(te)


@dataclass
class TrainAudit:
    w_train: pd.DataFrame
    audit: AuditResult
    normative: NormativeResult


def h3_train_audit(train: pd.DataFrame, cfg: Config) -> TrainAudit:
    """Normative model, criteria and weights using the training split only."""
    norm = compute_w(train, cfg, validation_fraction=0.0)
    audit = audit_labels(norm.w, train[LABEL].to_numpy(), cfg)
    return TrainAudit(w_train=norm.w, audit=audit, normative=norm)


def h3_features(cfg: Config) -> list[str]:
    """Classifier features: non-hippocampal region W-scores plus hippocampus W."""
    return [*cfg.columns.regions.others, cfg.columns.regions.hippocampus]


@dataclass
class H3Result:
    aucs: pd.DataFrame
    comparisons: pd.DataFrame
    verdict: str
    margin: float
    n_train: tuple[int, int]
    n_test: tuple[int, int]
    roc_inputs: dict[str, np.ndarray]
    train_flags: dict[str, int]


def h3(baseline: pd.DataFrame, cfg: Config) -> H3Result:
    """Train M0-M3 on the training split and compare test AUCs with DeLong."""
    tr_idx, te_idx = h3_split(baseline, cfg)
    train, test = baseline.loc[tr_idx], baseline.loc[te_idx]
    ta = h3_train_audit(train, cfg)
    w_test = w_scores(ta.normative.model, test)
    feats = h3_features(cfg)
    x_tr, x_te = ta.w_train[feats].to_numpy(), w_test[feats].to_numpy()
    y_tr, y_te = train[LABEL].to_numpy(), test[LABEL].to_numpy()
    preds = {}
    for m in MODELS:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x_tr, y_tr, logisticregression__sample_weight=ta.audit.weights[m])
        preds[m] = model.predict_proba(x_te)[:, 1]
    aucs, comps = [], []
    for m in MODELS:
        r = delong_paired(y_te, preds[m], preds["M0"])
        aucs.append({"model": m, "auc": r.auc_a, "ci_low": r.auc_a_ci[0],
                     "ci_high": r.auc_a_ci[1]})
        if m != "M0":
            comps.append({"comparison": f"{m} - M0", "difference": r.diff, "se": r.se,
                          "ci_low": r.ci_low, "ci_high": r.ci_high, "p_delong": r.p_value})
    comps_df = pd.DataFrame(comps)
    lo = comps_df.loc[comps_df["comparison"] == "M3 - M0", "ci_low"].item()
    margin = cfg.h3.noninferiority_margin
    verdict = "non-inferior" if lo > margin else "non-inferiority not shown"
    a = ta.audit
    return H3Result(
        aucs=pd.DataFrame(aucs), comparisons=comps_df, verdict=verdict, margin=margin,
        n_train=(int((y_tr == 0).sum()), int((y_tr == 1).sum())),
        n_test=(int((y_te == 0).sum()), int((y_te == 1).sum())),
        roc_inputs={"y": y_te, **preds},
        train_flags={"crit1": int(a.crit1.sum()), "crit2": int(a.crit2.sum()),
                     "double": int(a.double.sum())},
    )
