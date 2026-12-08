"""Tests for the normative model and W-scores."""

from __future__ import annotations

import numpy as np
import pytest

from labelaudit.normative import calibration_check, compute_w
from labelaudit.qc import prepare_cohort
from labelaudit.synthetic import make_synthetic


@pytest.fixture(scope="module")
def large_cohort(cfg):
    """A larger synthetic sample so that the check tests calibration, not sampling noise."""
    data = make_synthetic(seed=7, n_cn=3000, n_emci=300, mislabel_rate=0.45, cfg=cfg)
    return prepare_cohort(data, cfg).baseline


def test_heldout_cn_w_calibrated(cfg, large_cohort):
    res = compute_w(large_cohort, cfg)
    check = calibration_check(large_cohort, res)
    overall = check[check["group"] == "all"]
    assert overall["mean_w"].abs().max() <= 0.1
    assert (overall["sd_w"] - 1).abs().max() <= 0.1


def test_cn_w_out_of_sample_and_roles(cfg, synth):
    base = prepare_cohort(synth, cfg).baseline
    res = compute_w(base, cfg)
    assert set(res.role.unique()) == {"fit_cn", "validation_cn", "other"}
    assert (res.role[base["label"] == 1] == "other").all()
    n_val = (res.role == "validation_cn").sum()
    n_cn = (base["label"] == 0).sum()
    assert abs(n_val - 0.2 * n_cn) <= 1
    # Cross-fitted CN W differ from in-sample W of the full model.
    from labelaudit.normative import w_scores
    fit = res.role == "fit_cn"
    in_sample = w_scores(res.model, base[fit])
    assert not np.allclose(in_sample.to_numpy(), res.w[fit].to_numpy())


def test_emci_have_lower_hippocampus_w(cfg, synth):
    base = prepare_cohort(synth, cfg).baseline
    res = compute_w(base, cfg)
    hip = cfg.columns.regions.hippocampus
    assert res.w.loc[base["label"] == 1, hip].mean() < res.w.loc[base["label"] == 0, hip].mean()
