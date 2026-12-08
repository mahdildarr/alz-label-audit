"""Tests for the normative model and W-scores."""

from __future__ import annotations

import numpy as np
import pytest

from labelaudit.normative import calibration_check, compute_w
from labelaudit.qc import prepare_cohort
from labelaudit.synthetic import make_synthetic


@pytest.fixture(scope="module")
def large_check(cfg):
    """Held-out CN calibration on a synthetic sample with 3000 CN.

    About 525 CN are held out, so the standard error of a regional mean W is
    about 0.044 and the +/- 0.1 target is a test of bias rather than of noise.
    """
    data = make_synthetic(seed=cfg.seed, n_cn=3000, n_emci=310, mislabel_rate=0.45, cfg=cfg)
    base = prepare_cohort(data, cfg).baseline
    check = calibration_check(base, compute_w(base, cfg))
    return check[check["group"] == "all"].set_index("region")


@pytest.mark.parametrize("region", ["Hippocampus", "Entorhinal", "Fusiform", "MidTemp",
                                    "Amygdala", "InfTemp", "Parahippocampal"])
def test_normative_model_unbiased_in_every_region(cfg, large_check, region):
    assert region in cfg.columns.regions.all
    row = large_check.loc[region]
    assert row["n"] > 400
    assert abs(row["mean_w"]) <= 0.1, f"{region}: held-out CN mean W = {row['mean_w']:.3f}"
    assert abs(row["sd_w"] - 1) <= 0.1, f"{region}: held-out CN SD of W = {row['sd_w']:.3f}"


def test_every_configured_region_is_checked(cfg, large_check):
    assert set(large_check.index) == set(cfg.columns.regions.all)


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
