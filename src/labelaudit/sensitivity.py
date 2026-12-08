"""Sensitivity of flag counts, H1 and H2 to the hippocampus W threshold.

Criterion 1 and the normative model do not depend on the threshold, so they
are reused; criterion 2, double confirmation, weights, H1 and H2 are re-run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labelaudit.config import Config
from labelaudit.evaluate import MainAudit, h1, h2, outcome_sample
from labelaudit.io_adni import LABEL
from labelaudit.weights import audit_labels


def threshold_row(main: MainAudit, cfg: Config, threshold: float) -> dict:
    """Flag counts and main H1/H2 results for one hippocampus threshold."""
    table = main.table.copy()
    y = table[LABEL].to_numpy()
    audit = audit_labels(main.normative.w, y, cfg, threshold=threshold,
                         crit1_result=main.crit1)
    table["crit2"], table["double"] = audit.crit2, audit.double
    sample = outcome_sample(table)
    r1 = h1(sample, cfg)
    rates, diffs = h2(sample, cfg)
    rate = rates.set_index("group")["rate"]
    d = diffs.set_index("comparison")
    row = {
        "threshold": threshold,
        "n_crit1_emci": int((audit.crit1 & (y == 1)).sum()),
        "n_crit2": int(audit.crit2.sum()),
        "n_double": int(audit.double.sum()),
        "n_double_with_outcome": int(sample["double"].sum()),
        "h1_rate_flagged": r1.rates.loc[0, "rate"],
        "h1_rate_unflagged": r1.rates.loc[1, "rate"],
        "h1_or": r1.odds_ratio, "h1_or_ci_low": r1.or_ci[0], "h1_or_ci_high": r1.or_ci[1],
        "h1_p": r1.p_value, "h1_method": r1.method,
        "h2_rate_double": rate["Double confirmation"],
        "h2_rate_crit1": rate["Criterion 1 (any)"],
        "h2_rate_crit2": rate["Criterion 2 (any)"],
        "h2_diff_vs_crit1": d.loc["Double - criterion 1 (any)", "difference"],
        "h2_diff_vs_crit1_ci": (d.loc["Double - criterion 1 (any)", "ci_low"],
                                d.loc["Double - criterion 1 (any)", "ci_high"]),
        "h2_diff_vs_crit2": d.loc["Double - criterion 2 (any)", "difference"],
        "h2_diff_vs_crit2_ci": (d.loc["Double - criterion 2 (any)", "ci_low"],
                                d.loc["Double - criterion 2 (any)", "ci_high"]),
    }
    if "true_label" in table.columns:
        emci = table[LABEL] == 1
        truly_cn = table["true_label"] == "CN"
        dbl = table["double"] & emci
        row["synthetic_true_precision_double"] = (
            float(truly_cn[dbl].mean()) if dbl.any() else np.nan)
    return row


def run_sensitivity(main: MainAudit, cfg: Config) -> pd.DataFrame:
    """One row per threshold in ``cfg.sensitivity.hippocampus_thresholds``."""
    rows = [threshold_row(main, cfg, t) for t in cfg.sensitivity.hippocampus_thresholds]
    return pd.DataFrame(rows)
