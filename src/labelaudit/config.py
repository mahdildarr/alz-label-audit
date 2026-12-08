"""Load and validate the YAML configuration into typed dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    raw_dir: str
    out_dir: str


@dataclass(frozen=True)
class Tables:
    clinical: str
    mri: str


@dataclass(frozen=True)
class Cohort:
    phases: list[str]
    groups: list[str]
    max_visit_gap_days: int


@dataclass(frozen=True)
class Regions:
    hippocampus: str
    others: list[str]

    @property
    def all(self) -> list[str]:
        return [self.hippocampus, *self.others]


@dataclass(frozen=True)
class Neuropsych:
    memory: list[str]
    language: list[str]
    attention_executive: list[str]
    higher_is_worse: list[str]

    @property
    def domains(self) -> dict[str, list[str]]:
        return {
            "memory": list(self.memory),
            "language": list(self.language),
            "attention_executive": list(self.attention_executive),
        }

    @property
    def all_tests(self) -> list[str]:
        return [*self.memory, *self.language, *self.attention_executive]


@dataclass(frozen=True)
class DxValues:
    cn: str
    mci: str
    dementia: str


@dataclass(frozen=True)
class Columns:
    subject_id: str
    visit_date: str
    visit_code: str
    baseline_visit_code: str
    phase: str
    baseline_dx: str
    followup_dx: str
    dx_values: DxValues
    age: str
    sex: str
    education: str
    mri_date: str
    mri_qc: str | None
    mri_qc_pass: list[str]
    icv: str
    manufacturer: str
    regions: Regions
    neuropsych: Neuropsych
    faq: str
    forbidden_features: list[str] = field(default_factory=list)
    true_label: str | None = None


@dataclass(frozen=True)
class Normative:
    covariates: list[str]
    cn_cross_fit_folds: int
    validation_cn_fraction: float


@dataclass(frozen=True)
class Criterion1:
    cv_folds: int
    repeats: int
    flag_majority: float


@dataclass(frozen=True)
class Criterion2:
    hippocampus_w_threshold: float


@dataclass(frozen=True)
class Weights:
    floor: float


@dataclass(frozen=True)
class Followup:
    window_months: list[float]
    pick: str


@dataclass(frozen=True)
class JakBondi:
    impaired_sd: float
    faq_cutoff: float


@dataclass(frozen=True)
class H3:
    test_fraction: float
    noninferiority_margin: float


@dataclass(frozen=True)
class Sensitivity:
    hippocampus_thresholds: list[float]


@dataclass(frozen=True)
class Bootstrap:
    n: int


@dataclass(frozen=True)
class Config:
    seed: int
    paths: Paths
    tables: Tables
    cohort: Cohort
    columns: Columns
    normative: Normative
    criterion1: Criterion1
    criterion2: Criterion2
    weights: Weights
    followup: Followup
    jak_bondi: JakBondi
    h3: H3
    sensitivity: Sensitivity
    bootstrap: Bootstrap
    firth_if_events_below: int


COVARIATE_NAMES = {"age", "sex", "icv", "manufacturer", "education"}


def _require(d: dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ValueError(f"Missing config key '{where}.{key}'")
    return d[key]


def _build_columns(d: dict[str, Any]) -> Columns:
    regions = _require(d, "regions", "columns")
    neuro = _require(d, "neuropsych", "columns")
    dx = _require(d, "dx_values", "columns")
    simple = {
        k: _require(d, k, "columns")
        for k in (
            "subject_id", "visit_date", "visit_code", "baseline_visit_code", "phase",
            "baseline_dx", "followup_dx", "age", "sex", "education", "mri_date",
            "icv", "manufacturer", "faq",
        )
    }
    return Columns(
        **simple,
        dx_values=DxValues(**dx),
        mri_qc=d.get("mri_qc"),
        mri_qc_pass=list(d.get("mri_qc_pass") or []),
        regions=Regions(hippocampus=regions["hippocampus"], others=list(regions["others"])),
        neuropsych=Neuropsych(**{k: list(v) for k, v in neuro.items()}),
        forbidden_features=list(d.get("forbidden_features") or []),
        true_label=d.get("true_label"),
    )


def validate(cfg: Config) -> None:
    """Raise ValueError if the configuration is internally inconsistent."""
    if not 0.0 < cfg.normative.validation_cn_fraction < 0.5:
        raise ValueError("normative.validation_cn_fraction must be in (0, 0.5)")
    if cfg.normative.cn_cross_fit_folds < 2:
        raise ValueError("normative.cn_cross_fit_folds must be >= 2")
    unknown = set(cfg.normative.covariates) - COVARIATE_NAMES
    if unknown:
        raise ValueError(f"Unknown normative covariates: {sorted(unknown)}")
    if cfg.criterion1.cv_folds < 2 or cfg.criterion1.repeats < 1:
        raise ValueError("criterion1 needs cv_folds >= 2 and repeats >= 1")
    if not 0.0 < cfg.criterion1.flag_majority <= 1.0:
        raise ValueError("criterion1.flag_majority must be in (0, 1]")
    if not 0.0 < cfg.weights.floor <= 1.0:
        raise ValueError("weights.floor must be in (0, 1]")
    lo, hi = cfg.followup.window_months
    if not 0 <= lo < hi:
        raise ValueError("followup.window_months must be [low, high] with low < high")
    if cfg.followup.pick != "earliest_complete":
        raise ValueError("followup.pick supports only 'earliest_complete'")
    if not 0.0 < cfg.h3.test_fraction < 0.5:
        raise ValueError("h3.test_fraction must be in (0, 0.5)")
    regions = cfg.columns.regions
    if regions.hippocampus in regions.others:
        raise ValueError("The hippocampus column must not be listed in regions.others")
    leak = set(cfg.columns.forbidden_features) & set(regions.all)
    if leak:
        raise ValueError(f"Forbidden label-defining scores listed as regions: {sorted(leak)}")
    if set(cfg.columns.neuropsych.higher_is_worse) - set(cfg.columns.neuropsych.all_tests):
        raise ValueError("higher_is_worse lists a test that is not among the six tests")
    if len(cfg.cohort.groups) != 2:
        raise ValueError("cohort.groups must list exactly two values: [control, target]")


def from_dict(d: dict[str, Any]) -> Config:
    """Build a validated Config from a plain dictionary."""
    cfg = Config(
        seed=int(_require(d, "seed", "root")),
        paths=Paths(**_require(d, "paths", "root")),
        tables=Tables(**_require(d, "tables", "root")),
        cohort=Cohort(**_require(d, "cohort", "root")),
        columns=_build_columns(_require(d, "columns", "root")),
        normative=Normative(**_require(d, "normative", "root")),
        criterion1=Criterion1(**_require(d, "criterion1", "root")),
        criterion2=Criterion2(**_require(d, "criterion2", "root")),
        weights=Weights(**_require(d, "weights", "root")),
        followup=Followup(**_require(d, "followup", "root")),
        jak_bondi=JakBondi(**_require(d, "jak_bondi", "root")),
        h3=H3(**_require(d, "h3", "root")),
        sensitivity=Sensitivity(**_require(d, "sensitivity", "root")),
        bootstrap=Bootstrap(**d.get("bootstrap", {"n": 2000})),
        firth_if_events_below=int(_require(d, "firth_if_events_below", "root")),
    )
    validate(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    """Load a YAML file and return a validated Config."""
    with open(path, encoding="utf-8") as fh:
        return from_dict(yaml.safe_load(fh))


def load_raw(path: str | Path) -> dict[str, Any]:
    """Load the YAML as a plain dictionary (useful for overriding values in tests)."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
