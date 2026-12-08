"""Tests for the synthetic data generator."""

from __future__ import annotations

import numpy as np

from labelaudit.synthetic import make_synthetic


def test_cohort_sizes_and_mislabel_rate(cfg, synth):
    c = cfg.columns
    bl = synth["clinical"].query(f"{c.visit_code} == '{c.baseline_visit_code}'")
    in_cohort = bl[bl[c.phase].isin(cfg.cohort.phases) & bl[c.baseline_dx].isin(cfg.cohort.groups)]
    counts = in_cohort[c.baseline_dx].value_counts()
    assert counts["CN"] == 300
    assert counts["EMCI"] == 310
    emci = in_cohort[in_cohort[c.baseline_dx] == "EMCI"]
    rate = (emci[c.true_label] == "CN").mean()
    assert 0.35 < rate < 0.55


def test_columns_follow_config(cfg, synth):
    c = cfg.columns
    clin, mri = synth["clinical"], synth["mri"]
    for col in [c.subject_id, c.visit_date, c.baseline_dx, c.followup_dx, c.age, c.sex,
                c.education, c.faq, *c.neuropsych.all_tests]:
        assert col in clin.columns
    for col in [c.subject_id, c.mri_date, c.icv, c.manufacturer, *c.regions.all]:
        assert col in mri.columns


def test_reproducible(cfg):
    a = make_synthetic(seed=1, n_cn=20, n_emci=20, mislabel_rate=0.45, cfg=cfg)
    b = make_synthetic(seed=1, n_cn=20, n_emci=20, mislabel_rate=0.45, cfg=cfg)
    assert a["clinical"].equals(b["clinical"])
    assert a["mri"].equals(b["mri"])


def test_impaired_have_smaller_hippocampus(cfg, synth):
    c = cfg.columns
    bl = synth["clinical"].query(f"{c.visit_code} == 'bl'")[[c.subject_id, c.true_label]]
    m = synth["mri"].merge(bl, on=c.subject_id)
    rel = m[c.regions.hippocampus] / m[c.icv]
    assert np.nanmean(rel[m[c.true_label] == "MCI"]) < np.nanmean(rel[m[c.true_label] == "CN"])
