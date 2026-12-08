"""Double confirmation, sample weights and the M0-M3 weight vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from labelaudit.config import Config
from labelaudit.criteria import criterion1, criterion2

MODELS = ("M0", "M1", "M2", "M3")


@dataclass
class AuditResult:
    """Flags of both criteria, double confirmation, own-label probability and weights."""

    crit1: np.ndarray
    crit2: np.ndarray
    double: np.ndarray
    own_prob: np.ndarray
    weights: dict[str, np.ndarray]


def double_confirm(crit1: np.ndarray, crit2: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Both criteria agree; only target-labelled (EMCI) people can be double-flagged."""
    return np.asarray(crit1, bool) & np.asarray(crit2, bool) & (np.asarray(y) == 1)


def weight_vector(flags: np.ndarray, own_prob: np.ndarray, floor: float) -> np.ndarray:
    """Down-weighted people get max(floor, own-label probability); everyone else 1."""
    w = np.maximum(floor, np.asarray(own_prob, dtype=float))
    return np.where(np.asarray(flags, bool), np.minimum(w, 1.0), 1.0)


def model_weights(crit1: np.ndarray, crit2: np.ndarray, double: np.ndarray,
                  own_prob: np.ndarray, floor: float) -> dict[str, np.ndarray]:
    """Weight vectors: M0 none, M1 criterion 1, M2 criterion 2, M3 double confirmation."""
    return {
        "M0": np.ones(len(own_prob)),
        "M1": weight_vector(crit1, own_prob, floor),
        "M2": weight_vector(crit2, own_prob, floor),
        "M3": weight_vector(double, own_prob, floor),
    }


def audit_labels(w: pd.DataFrame, y: np.ndarray, cfg: Config, threshold: float | None = None,
                 seed: int | None = None, crit1_result=None) -> AuditResult:
    """Run both criteria on W-scores and build the four weight vectors.

    ``crit1_result`` may be passed to reuse criterion 1 (it does not depend on
    the hippocampus threshold).
    """
    thr = cfg.criterion2.hippocampus_w_threshold if threshold is None else threshold
    c1 = crit1_result or criterion1(w, y, cfg, seed=seed)
    c2 = criterion2(w[cfg.columns.regions.hippocampus].to_numpy(), y, thr)
    dbl = double_confirm(c1.flag, c2, y)
    weights = model_weights(c1.flag, c2, dbl, c1.own_prob, cfg.weights.floor)
    return AuditResult(crit1=c1.flag, crit2=c2, double=dbl, own_prob=c1.own_prob,
                       weights=weights)


def flag_summary(audit: AuditResult, y: np.ndarray) -> pd.DataFrame:
    """Aggregate flag counts, overlap and mean weights of flagged people."""
    y = np.asarray(y)
    emci = y == 1
    c1e, c2e = audit.crit1 & emci, audit.crit2 & emci
    both = int((c1e & c2e).sum())
    union = int((c1e | c2e).sum())
    rows = [
        ("Criterion 1 flags, CN-labelled", int((audit.crit1 & ~emci).sum())),
        ("Criterion 1 flags, EMCI-labelled", int(c1e.sum())),
        ("Criterion 2 flags, EMCI-labelled (CN never flagged)", int(c2e.sum())),
        ("Double-confirmed (both criteria, EMCI only)", int(audit.double.sum())),
        ("Overlap among EMCI: n flagged by both", both),
        ("Overlap among EMCI: Jaccard index", both / union if union else float("nan")),
        ("EMCI-labelled total", int(emci.sum())),
        ("CN-labelled total", int((~emci).sum())),
    ]
    flagsets = {"M1": audit.crit1, "M2": audit.crit2, "M3": audit.double}
    for m, f in flagsets.items():
        val = float(audit.weights[m][f].mean()) if f.any() else float("nan")
        rows.append((f"Mean weight of down-weighted people, {m}", val))
    return pd.DataFrame(rows, columns=["quantity", "value"])
