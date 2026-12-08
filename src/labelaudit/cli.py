"""Command line interface: ``labelaudit synth`` and ``labelaudit run``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from labelaudit.config import Config, load_config
from labelaudit.evaluate import h1, h2, h3, outcome_sample, run_main_audit, true_precision
from labelaudit.io_adni import LABEL, read_tables
from labelaudit.normative import calibration_check
from labelaudit.qc import prepare_cohort
from labelaudit.report import Results, write_report
from labelaudit.sensitivity import run_sensitivity
from labelaudit.synthetic import DEFAULT_CONFIG_PATH, write_synthetic
from labelaudit.weights import flag_summary

app = typer.Typer(add_completion=False, help="Audit early MCI labels with MRI double confirmation.")


def run_pipeline(data_dir: str | Path, cfg: Config) -> Results:
    """Load data, run every analysis and return the aggregate results."""
    start = time.perf_counter()
    cohort = prepare_cohort(read_tables(data_dir, cfg), cfg)
    main = run_main_audit(cohort, cfg)
    t = main.table
    elig = t["eligible"].fillna(False).astype(bool)
    cohort.flow.add_counts("Eligible follow-up visit 12-24 months (H1/H2 use EMCI only)",
                           int((elig & (t[LABEL] == 0)).sum()),
                           int((elig & (t[LABEL] == 1)).sum()))
    sample = outcome_sample(t)
    h2_rates, h2_diffs = h2(sample, cfg)
    res = Results(
        data_dir=str(data_dir),
        flow=cohort.flow.to_frame(),
        normative_check=calibration_check(cohort.baseline, main.normative),
        flags=flag_summary(main.audit, t[LABEL].to_numpy()),
        true_precision=true_precision(t),
        h1=h1(sample, cfg),
        h2_rates=h2_rates,
        h2_diffs=h2_diffs,
        h3=h3(cohort.baseline, cfg),
        sensitivity=run_sensitivity(main, cfg),
        main=main,
    )
    res.runtime_s = time.perf_counter() - start
    return res


@app.command()
def synth(
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data/synthetic"),
    config: Annotated[Path, typer.Option(help="YAML configuration.")] = DEFAULT_CONFIG_PATH,
    seed: Annotated[int | None, typer.Option(help="Seed (defaults to config seed).")] = None,
    n_cn: Annotated[int, typer.Option(help="Number of CN subjects.")] = 300,
    n_emci: Annotated[int, typer.Option(help="Number of EMCI-labelled subjects.")] = 310,
    mislabel_rate: Annotated[
        float, typer.Option(help="P(EMCI-labelled subject is truly CN).")] = 0.45,
) -> None:
    """Generate synthetic ADNI-like tables with known ground truth."""
    cfg = load_config(config)
    paths = write_synthetic(out, cfg=cfg, seed=cfg.seed if seed is None else seed,
                            n_cn=n_cn, n_emci=n_emci, mislabel_rate=mislabel_rate)
    for p in paths:
        typer.echo(f"wrote {p}")


@app.command()
def run(
    data: Annotated[Path, typer.Option(help="Directory with the clinical and MRI tables.")],
    config: Annotated[Path, typer.Option(help="YAML configuration.")] = DEFAULT_CONFIG_PATH,
    out: Annotated[
        Path | None, typer.Option(help="Output directory (defaults to paths.out_dir).")] = None,
) -> None:
    """Run the full audit and write aggregate outputs."""
    cfg = load_config(config)
    out_dir = out or Path(cfg.paths.out_dir)
    res = run_pipeline(data, cfg)
    write_report(res, cfg, out_dir)
    typer.echo(f"Finished in {res.runtime_s:.1f} s. Aggregate outputs in {out_dir}/; "
               f"subject-level table in {out_dir}/subject_level/ (do not share).")
    typer.echo(f"H1 adjusted OR {res.h1.odds_ratio:.2f}; H3 verdict: {res.h3.verdict}.")


if __name__ == "__main__":
    app()
