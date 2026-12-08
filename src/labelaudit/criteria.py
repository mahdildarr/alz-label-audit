"""The two independent flagging criteria.

Criterion 1 (model-based): repeated cross-validated logistic regression on the
W-scores of the non-hippocampal regions, followed by binary confident learning.
Criterion 2 (hippocampus): an EMCI-labelled person whose hippocampus W-score is
above a threshold (no atrophy relative to CN norms) is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from labelaudit.config import Config


def criterion1_features(cfg: Config) -> list[str]:
    """Feature columns of criterion 1: the non-hippocampal region W-scores only."""
    feats = list(cfg.columns.regions.others)
    if cfg.columns.regions.hippocampus in feats:
        raise ValueError("Criterion 1 must not use the hippocampus")
    bad = set(feats) & set(cfg.columns.forbidden_features)
    if bad:
        raise ValueError(f"Criterion 1 must not use label-defining scores: {sorted(bad)}")
    return feats


def confident_learning_issues(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Binary confident-learning label issues (after Northcutt et al., 2021).

    ``probs`` holds out-of-fold predicted probabilities with shape (n, 2),
    column k = P(class k). For each class k the per-class threshold t_k is the
    mean of P(class k) over samples labelled k, i.e. the model's average
    self-confidence for that class. A sample labelled y is a label issue when
    the probability of the other class reaches that class's threshold
    (p_other >= t_other) and exceeds the probability of the given label
    (p_other > p_y). With two classes this is the off-diagonal of the confident
    joint restricted to cases where the other class is also the more likely one.
    """
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    thresholds = np.array([probs[y == k, k].mean() for k in (0, 1)])
    other = 1 - y
    p_other = probs[np.arange(len(y)), other]
    p_given = probs[np.arange(len(y)), y]
    return (p_other >= thresholds[other]) & (p_other > p_given)


def oof_probabilities(x: np.ndarray, y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold P(class 1) from standardised L2 logistic regression."""
    p = np.empty(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(x, y):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x[tr], y[tr])
        p[te] = model.predict_proba(x[te])[:, 1]
    return p


@dataclass
class Criterion1Result:
    """Final flags, per-sample flag frequency and mean own-label probability."""

    flag: np.ndarray
    flag_rate: np.ndarray
    own_prob: np.ndarray
    features: list[str]


def criterion1(w: pd.DataFrame, y: np.ndarray, cfg: Config, seed: int | None = None
               ) -> Criterion1Result:
    """Run repeated cross-validated confident learning on non-hippocampal W-scores."""
    seed = cfg.seed if seed is None else seed
    feats = criterion1_features(cfg)
    x = w[feats].to_numpy(dtype=float)
    y = np.asarray(y, dtype=int)
    c = cfg.criterion1
    flags = np.zeros((c.repeats, len(y)), dtype=bool)
    own = np.zeros((c.repeats, len(y)))
    for r in range(1, c.repeats + 1):
        p1 = oof_probabilities(x, y, c.cv_folds, seed + r)
        probs = np.column_stack([1 - p1, p1])
        flags[r - 1] = confident_learning_issues(probs, y)
        own[r - 1] = probs[np.arange(len(y)), y]
    rate = flags.mean(axis=0)
    return Criterion1Result(flag=rate >= c.flag_majority, flag_rate=rate,
                            own_prob=own.mean(axis=0), features=feats)


def criterion2(hippocampus_w: np.ndarray, y: np.ndarray, threshold: float) -> np.ndarray:
    """Flag target-labelled (EMCI) people with hippocampus W above ``threshold``.

    Control-labelled (CN) people are never flagged by this criterion.
    """
    return (np.asarray(y) == 1) & (np.asarray(hippocampus_w, dtype=float) > threshold)
