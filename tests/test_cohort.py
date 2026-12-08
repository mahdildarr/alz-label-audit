"""Tests for loading, MRI matching and QC."""

from __future__ import annotations

import pandas as pd

from labelaudit.matching import match_nearest
from labelaudit.qc import prepare_cohort


def test_match_nearest_picks_closest_within_gap():
    left = pd.DataFrame({"id": [1, 2, 3], "d": pd.to_datetime(["2020-01-01"] * 3)})
    right = pd.DataFrame({
        "id": [1, 1, 2, 3],
        "s": pd.to_datetime(["2020-03-01", "2020-01-10", "2020-12-01", "2020-06-30"]),
        "v": [10, 11, 20, 30],
    })
    out = match_nearest(left, right, on="id", left_date="d", right_date="s", max_gap_days=182)
    assert list(out["id"]) == [1, 3]
    assert out.loc[out["id"] == 1, "v"].item() == 11
    assert out.loc[out["id"] == 3, "gap_days"].item() == 181


def test_prepare_cohort_flow_and_filters(cfg, synth):
    cohort = prepare_cohort(synth, cfg)
    base = cohort.baseline
    assert base["subject_id"].is_unique
    assert set(base["baseline_dx"]) <= set(cfg.cohort.groups)
    assert set(base["phase"]) <= set(cfg.cohort.phases)
    assert base[["icv", *cfg.columns.regions.all]].notna().all().all()
    assert (base["gap_days"] <= cfg.cohort.max_visit_gap_days).all()
    flow = cohort.flow.to_frame()
    totals = flow["n_CN"] + flow["n_EMCI"]
    assert (totals.diff().dropna() <= 0).all()
    assert flow["n_CN"].iloc[-1] == (base["label"] == 0).sum()


def test_forbidden_scores_are_dropped(cfg, synth):
    cohort = prepare_cohort(synth, cfg)
    for name in cfg.columns.forbidden_features:
        assert name not in cohort.baseline.columns
        assert name not in cohort.visits.columns
