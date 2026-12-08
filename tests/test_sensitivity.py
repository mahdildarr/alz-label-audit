"""Tests for the hippocampus threshold sensitivity analysis."""

from __future__ import annotations

from labelaudit.evaluate import run_main_audit
from labelaudit.qc import prepare_cohort
from labelaudit.sensitivity import run_sensitivity


def test_sensitivity_monotone_counts(cfg, synth):
    main = run_main_audit(prepare_cohort(synth, cfg), cfg)
    tab = run_sensitivity(main, cfg)
    assert tab["threshold"].tolist() == cfg.sensitivity.hippocampus_thresholds
    assert tab["n_crit2"].is_monotonic_decreasing
    assert tab["n_double"].is_monotonic_decreasing
    assert tab["n_crit1_emci"].nunique() == 1
    default = tab[tab["threshold"] == cfg.criterion2.hippocampus_w_threshold]
    assert default["n_double"].item() == int(main.table["double"].sum())
