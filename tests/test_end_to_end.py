"""End-to-end run of the CLI on freshly generated synthetic data."""

from __future__ import annotations

import time

import pandas as pd
from typer.testing import CliRunner

from labelaudit.cli import app

EXPECTED = ["flow_table.md", "normative_check.md", "flags_summary.md", "h1.md", "h2.md",
            "h3.md", "sensitivity.md", "summary.md", "figures/w_heldout_cn.png",
            "figures/hippocampus_w_by_label.png", "figures/roc_m0_m3.png"]


def test_cli_synth_then_run(tmp_path):
    runner = CliRunner()
    data, out = tmp_path / "synthetic", tmp_path / "outputs"
    res = runner.invoke(app, ["synth", "--out", str(data)])
    assert res.exit_code == 0, res.output
    start = time.perf_counter()
    res = runner.invoke(app, ["run", "--data", str(data), "--out", str(out)])
    elapsed = time.perf_counter() - start
    assert res.exit_code == 0, res.output
    assert elapsed < 120
    for name in EXPECTED:
        assert (out / name).exists(), name
    # Subject-level output only under subject_level/.
    subject_files = [p for p in out.rglob("*.csv") if "subject_id" in p.read_text()[:500]]
    assert all("subject_level" in p.parts for p in subject_files)
    tp = pd.read_csv(out / "tables" / "synthetic_true_precision.csv").set_index("group")
    assert tp.loc["Double confirmation", "precision"] > tp.loc["Criterion 1 (any)", "precision"]
    assert tp.loc["Double confirmation", "precision"] > tp.loc["Criterion 2 (any)", "precision"]
