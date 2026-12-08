# alz-label-audit

A Python tool that checks the reliability of early MCI (EMCI) labels in ADNI
using MRI-derived regional brain volumes. It flags labels that are likely to be
wrong, down-weights them in later models without removing anyone, and checks the
flags against follow-up cognition. It runs on tabular data only (no images, no
GPU) and writes aggregate results only.

## Installation

Requires Python 3.11 or newer. No GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start on synthetic data

```bash
labelaudit synth --out data/synthetic
labelaudit run --data data/synthetic --config config/default.yaml
pytest
ruff check .
```

The synthetic generator creates 300 CN and 310 EMCI-labelled participants. Each
EMCI participant is truly CN with probability 0.45. It also adds some
out-of-cohort participants, failed QC scans, unmatched scans and missing
values, so every filter in the pipeline gets exercised. The synthetic-only
column `true_label` allows the true precision of each flag set to be reported.

## Running on ADNI

ADNI data are not included and never will be. You need your own approved ADNI
data access. Put the data under `data/raw/` (gitignored) as two CSV tables,
named in `config/default.yaml` under `tables`:

- `clinical.csv`: one row per subject-visit (for example derived from
  ADNIMERGE). It needs subject ID, visit code, visit date, enrollment protocol,
  baseline diagnosis, visit diagnosis, baseline age, sex, education, the six
  neuropsychological tests and FAQ.
- `mri.csv`: one row per scan with FreeSurfer 5.1 regional volumes, ICV, scan
  date, scanner manufacturer and (optionally) the overall QC status.

Check every column name in `config/default.yaml` against the ADNI data
dictionary before running. Then:

```bash
labelaudit run --data data/raw --config config/default.yaml
```

## Outputs

`labelaudit run` writes aggregate tables and figures to `outputs/`, starting with
`outputs/summary.md`. A subject-level table is written to
`outputs/subject_level/`, which is gitignored and must not be shared.

All column names and parameters are set in `config/default.yaml`.

## License

MIT. See `LICENSE`.
