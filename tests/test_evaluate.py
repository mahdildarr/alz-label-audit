"""Tests for the H1-H3 analyses and train/test separation."""

from __future__ import annotations

import numpy as np
import pytest

from labelaudit.evaluate import (
    h1,
    h2,
    h3,
    h3_split,
    h3_train_audit,
    outcome_sample,
    run_main_audit,
    true_precision,
)
from labelaudit.qc import prepare_cohort
from labelaudit.weights import MODELS


@pytest.fixture(scope="module")
def cohort(cfg, synth):
    return prepare_cohort(synth, cfg)


@pytest.fixture(scope="module")
def main(cfg, cohort):
    return run_main_audit(cohort, cfg)


def test_h3_split_has_no_shared_subjects(cfg, cohort):
    base = cohort.baseline
    tr, te = h3_split(base, cfg)
    assert set(base.loc[tr, "subject_id"]).isdisjoint(base.loc[te, "subject_id"])
    assert len(tr) + len(te) == len(base)


def test_test_split_does_not_affect_training_weights(cfg, cohort):
    base = cohort.baseline
    tr, te = h3_split(base, cfg)
    ref = h3_train_audit(base.loc[tr], cfg)
    mutated = base.copy()
    mutated.loc[te, "label"] = 1 - mutated.loc[te, "label"]
    hip = cfg.columns.regions.hippocampus
    mutated.loc[te, hip] = mutated.loc[te, hip] * 0.5
    again = h3_train_audit(mutated.loc[tr], cfg)
    for m in MODELS:
        assert np.array_equal(ref.audit.weights[m], again.audit.weights[m])
    assert np.allclose(ref.w_train.to_numpy(), again.w_train.to_numpy())


def test_h1_and_h2_run(cfg, main):
    sample = outcome_sample(main.table)
    res = h1(sample, cfg)
    assert res.method in {"logistic", "firth"}
    assert res.odds_ratio > 0 and res.or_ci[0] < res.odds_ratio < res.or_ci[1]
    assert res.rates["n"].sum() == len(sample)
    rates, diffs = h2(sample, cfg)
    assert len(diffs) == 2
    assert (diffs["ci_low"] <= diffs["ci_high"]).all()
    assert rates.loc[rates["group"] == "Double confirmation", "n"].item() == sample["double"].sum()


def test_h1_uses_firth_with_few_events(cfg, main):
    sample = outcome_sample(main.table)
    small = sample[~sample["double"] | (sample["reversion"] == 0)
                   | (sample.groupby("double").cumcount() < 3)]
    res = h1(small, cfg)
    assert res.method == "firth"
    assert np.isfinite(res.fisher_p)


def test_synthetic_true_precision_double_best(main):
    tp = true_precision(main.table).set_index("group")["precision"]
    assert tp["Double confirmation"] > tp["Criterion 1 (any)"]
    assert tp["Double confirmation"] > tp["Criterion 2 (any)"]


def test_h3_runs(cfg, cohort):
    res = h3(cohort.baseline, cfg)
    assert set(res.aucs["model"]) == set(MODELS)
    assert res.verdict in {"non-inferior", "non-inferiority not shown"}
    assert ((res.aucs["auc"] > 0.5) & (res.aucs["auc"] <= 1)).all()
