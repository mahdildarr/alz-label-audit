"""Tests for the two criteria, double confirmation and weights."""

from __future__ import annotations

import numpy as np
import pytest

from labelaudit.criteria import (
    confident_learning_issues,
    criterion1,
    criterion1_features,
    criterion2,
)
from labelaudit.normative import compute_w
from labelaudit.qc import prepare_cohort
from labelaudit.weights import audit_labels, weight_vector


@pytest.fixture(scope="module")
def audited(cfg, synth):
    base = prepare_cohort(synth, cfg).baseline
    res = compute_w(base, cfg)
    y = base["label"].to_numpy()
    return base, res.w, y, audit_labels(res.w, y, cfg)


def test_criterion1_never_uses_hippocampus(cfg):
    feats = criterion1_features(cfg)
    assert cfg.columns.regions.hippocampus not in feats
    assert feats == list(cfg.columns.regions.others)
    assert not set(feats) & set(cfg.columns.forbidden_features)


def test_criterion1_ignores_hippocampus_values(cfg, audited):
    _, w, y, _ = audited
    a = criterion1(w, y, cfg)
    w2 = w.copy()
    w2[cfg.columns.regions.hippocampus] = np.random.default_rng(0).normal(size=len(w2))
    b = criterion1(w2, y, cfg)
    assert np.array_equal(a.flag, b.flag)
    assert np.allclose(a.own_prob, b.own_prob)


def test_confident_learning_rule():
    y = np.array([0, 0, 0, 1, 1, 1])
    p1 = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.2])
    probs = np.column_stack([1 - p1, p1])
    # t0 = mean(0.9, 0.8, 0.1) = 0.6, t1 = mean(0.8, 0.7, 0.2) = 0.5667
    issues = confident_learning_issues(probs, y)
    assert issues.tolist() == [False, False, True, False, False, True]


def test_confident_learning_matches_cleanlab_subset():
    cleanlab = pytest.importorskip("cleanlab.filter")
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p1 = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.25, 300), 0.01, 0.99)
    probs = np.column_stack([1 - p1, p1])
    ours = confident_learning_issues(probs, y)
    theirs = cleanlab.find_label_issues(y, probs, filter_by="confident_learning")
    assert not (ours & ~theirs).any()


def test_criterion2_never_flags_cn():
    y = np.array([0, 0, 1, 1])
    hip = np.array([2.0, 3.0, 1.0, -1.0])
    assert criterion2(hip, y, 0.0).tolist() == [False, False, True, False]


def test_weights_ranges_and_nesting(cfg, audited):
    _, _, y, audit = audited
    flagsets = {"M1": audit.crit1, "M2": audit.crit2, "M3": audit.double}
    assert np.all(audit.weights["M0"] == 1)
    for m, f in flagsets.items():
        w = audit.weights[m]
        assert np.all((w[f] >= cfg.weights.floor) & (w[f] <= 1))
        assert np.all(w[~f] == 1.0)
    assert not (audit.double & ~(audit.crit1 & audit.crit2)).any()
    assert not (audit.double & (y == 0)).any()


def test_weight_floor():
    w = weight_vector(np.array([True, True, False]), np.array([0.02, 0.6, 0.01]), 0.1)
    assert w.tolist() == [0.1, 0.6, 1.0]


def test_double_more_precise_on_synthetic(audited):
    base, _, y, audit = audited
    truly_cn = (base["true_label"] == "CN").to_numpy()
    emci = y == 1

    def precision(f):
        f = f & emci
        return truly_cn[f].mean()

    assert precision(audit.double) > precision(audit.crit1)
    assert precision(audit.double) > precision(audit.crit2)
