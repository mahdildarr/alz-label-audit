"""Load ADNI-like tables and map configured column names to internal names.

Real and synthetic data go through the same functions. Only the column names
listed in the configuration are used; nothing is hard-coded here. This module
never prints or summarises row-level content.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from labelaudit.config import Config

# Internal names used throughout the package.
SUBJECT = "subject_id"
LABEL = "label"  # 0 = control group (CN), 1 = target group (EMCI)


def read_tables(data_dir: str | Path, cfg: Config) -> dict[str, pd.DataFrame]:
    """Read the clinical and MRI tables named in ``cfg.tables`` from ``data_dir``."""
    data_dir = Path(data_dir)
    out = {}
    for key in ("clinical", "mri"):
        path = data_dir / getattr(cfg.tables, key)
        if not path.exists():
            raise FileNotFoundError(f"Expected table '{key}' at {path}")
        out[key] = pd.read_csv(path, low_memory=False)
    return out


def _check_columns(df: pd.DataFrame, needed: list[str], table: str) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"{table} table is missing configured columns: {missing}")


def clinical_rename_map(cfg: Config) -> dict[str, str]:
    """Map configured clinical column names to internal names."""
    c = cfg.columns
    return {
        c.subject_id: SUBJECT, c.visit_code: "visit_code", c.visit_date: "visit_date",
        c.phase: "phase", c.baseline_dx: "baseline_dx", c.followup_dx: "dx",
        c.age: "age", c.sex: "sex", c.education: "education",
    }


def standardize_clinical(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Select and rename clinical columns; parse visit dates.

    Neuropsych tests and FAQ keep their configured names. Label-defining
    scores (``columns.forbidden_features``) are dropped here so that no later
    step can use them as features.
    """
    c = cfg.columns
    rename = clinical_rename_map(cfg)
    keep_as_is = [*c.neuropsych.all_tests, c.faq]
    _check_columns(df, list(rename) + keep_as_is, "clinical")
    cols = list(rename) + keep_as_is
    if c.true_label and c.true_label in df.columns:
        cols.append(c.true_label)
    out = df[cols].rename(columns=rename)
    if c.true_label and c.true_label in out.columns:
        out = out.rename(columns={c.true_label: "true_label"})
    out = out.drop(columns=[f for f in c.forbidden_features if f in out.columns])
    out["visit_date"] = pd.to_datetime(out["visit_date"], errors="coerce")
    return out


def standardize_mri(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Select and rename MRI columns; parse scan dates. Region names are kept."""
    c = cfg.columns
    rename = {c.subject_id: SUBJECT, c.mri_date: "mri_date", c.icv: "icv",
              c.manufacturer: "manufacturer"}
    if c.mri_qc:
        rename[c.mri_qc] = "mri_qc"
    _check_columns(df, list(rename) + c.regions.all, "MRI")
    out = df[list(rename) + c.regions.all].rename(columns=rename)
    out["mri_date"] = pd.to_datetime(out["mri_date"], errors="coerce")
    return out


def baseline_visits(clin: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One baseline clinical row per subject (first by date if duplicated)."""
    bl = clin[clin["visit_code"].astype(str) == cfg.columns.baseline_visit_code]
    bl = bl.sort_values("visit_date").drop_duplicates(SUBJECT, keep="first")
    return bl.reset_index(drop=True)


def add_label(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add the binary label: 1 for the target group (EMCI), 0 for the control group."""
    out = df.copy()
    out[LABEL] = (out["baseline_dx"] == cfg.cohort.groups[1]).astype(int)
    return out
