"""Cohort selection, QC filters and the participant flow table."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from labelaudit.config import Config
from labelaudit.io_adni import (
    LABEL,
    SUBJECT,
    add_label,
    baseline_visits,
    standardize_clinical,
    standardize_mri,
)
from labelaudit.matching import match_nearest


@dataclass
class FlowTable:
    """Number of control and target participants remaining after each step."""

    groups: list[str]
    rows: list[dict] = field(default_factory=list)

    def add(self, step: str, df: pd.DataFrame, dx_col: str = "baseline_dx") -> None:
        counts = df[dx_col].value_counts() if len(df) else pd.Series(dtype=int)
        self.rows.append({
            "step": step,
            f"n_{self.groups[0]}": int(counts.get(self.groups[0], 0)),
            f"n_{self.groups[1]}": int(counts.get(self.groups[1], 0)),
        })

    def add_counts(self, step: str, n_control: int, n_target: int) -> None:
        self.rows.append({"step": step, f"n_{self.groups[0]}": int(n_control),
                          f"n_{self.groups[1]}": int(n_target)})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


@dataclass
class CohortData:
    """Analysis-ready baseline table, all clinical visits, and the flow table."""

    baseline: pd.DataFrame
    visits: pd.DataFrame
    flow: FlowTable


def qc_filters(df: pd.DataFrame, cfg: Config, flow: FlowTable) -> pd.DataFrame:
    """Drop rows failing FreeSurfer QC, missing ICV/regions, or missing covariates."""
    c = cfg.columns
    if c.mri_qc:
        df = df[df["mri_qc"].isin(c.mri_qc_pass)]
        flow.add("FreeSurfer QC pass", df)
    df = df.dropna(subset=["icv", *c.regions.all])
    flow.add("ICV and all regions present", df)
    df = df.dropna(subset=["age", "sex", "education", "manufacturer"])
    flow.add("Age, sex, education, manufacturer present", df)
    return df


def prepare_cohort(tables: dict[str, pd.DataFrame], cfg: Config) -> CohortData:
    """Select the baseline cohort, match MRI, apply QC, and record the flow."""
    groups = cfg.cohort.groups
    flow = FlowTable(groups=groups)
    clin = standardize_clinical(tables["clinical"], cfg)
    mri = standardize_mri(tables["mri"], cfg)
    bl = baseline_visits(clin, cfg)
    flow.add("Baseline visits with baseline dx in groups (all phases)",
             bl[bl["baseline_dx"].isin(groups)])
    bl = bl[bl["phase"].isin(cfg.cohort.phases) & bl["baseline_dx"].isin(groups)]
    flow.add(f"Phase in {cfg.cohort.phases}", bl)
    matched = match_nearest(bl, mri, on=SUBJECT, left_date="visit_date", right_date="mri_date",
                            max_gap_days=cfg.cohort.max_visit_gap_days)
    flow.add(f"MRI within {cfg.cohort.max_visit_gap_days} days of baseline visit", matched)
    base = qc_filters(matched, cfg, flow)
    base = add_label(base, cfg).reset_index(drop=True)
    visits = clin[clin[SUBJECT].isin(base[SUBJECT])].reset_index(drop=True)
    return CohortData(baseline=base, visits=visits, flow=flow)


def label_counts(df: pd.DataFrame) -> tuple[int, int]:
    """Return (n control, n target) using the binary label column."""
    return int((df[LABEL] == 0).sum()), int((df[LABEL] == 1).sum())
