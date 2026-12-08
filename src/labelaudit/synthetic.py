"""Synthetic ADNI-like data with known ground truth.

The generator writes two tables that mimic the structure of the real inputs:

* a clinical table with one row per subject-visit (baseline plus follow-ups at
  about 12 and 24 months) holding demographics, diagnosis, the six Jak/Bondi
  neuropsychological tests, FAQ and two label-defining scores that must never
  be used as features;
* an MRI table with one row per scan holding FreeSurfer-like regional volumes,
  ICV, scanner manufacturer and a QC flag.

Column names come from the configuration so that ``io_adni`` loads synthetic
and real data with exactly the same code. The synthetic-only column
``true_label`` records the latent truth ("CN", "MCI" or "Dementia").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from labelaudit.config import Config, load_config

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

# Typical volumes (mm^3) and extra atrophy for truly impaired people (in SD units).
REGION_MEANS = {
    "Hippocampus": 7200.0, "Entorhinal": 3700.0, "Fusiform": 18000.0, "MidTemp": 20000.0,
    "Amygdala": 1600.0, "InfTemp": 19500.0, "Parahippocampal": 2100.0,
}
REGION_ATROPHY = {
    "Hippocampus": 1.1, "Entorhinal": 1.0, "Amygdala": 0.7, "Parahippocampal": 0.6,
    "MidTemp": 0.5, "InfTemp": 0.5, "Fusiform": 0.4,
}
MANUFACTURERS = ["Siemens", "GE", "Philips"]
MANUFACTURER_P = [0.45, 0.35, 0.20]
MANUFACTURER_OFFSET = {"Siemens": 0.0, "GE": 0.015, "Philips": -0.02}
REL_SD = 0.08  # residual SD of a volume relative to its mean

# Neuropsych: (mean at age 72 / 16 y education, SD, min, max)
TEST_SPECS = {
    "AVDEL30MIN": (7.5, 3.5, 0, 15), "AVDELTOT": (12.5, 2.5, 0, 15),
    "BNTTOTAL": (27.0, 2.5, 0, 30), "CATANIMSC": (20.0, 5.0, 0, 50),
    "TRAASCOR": (35.0, 12.0, 10, 150), "TRABSCOR": (90.0, 40.0, 20, 300),
}
# Mean z by cognitive state and domain (lower = worse).
STATE_Z = {
    "normal": {"memory": 0.0, "language": 0.0, "attention_executive": 0.0},
    "mild": {"memory": -0.6, "language": -0.2, "attention_executive": -0.2},
    "impaired": {"memory": -2.0, "language": -0.7, "attention_executive": -0.7},
    "dementia": {"memory": -3.0, "language": -1.6, "attention_executive": -1.6},
    # Follow-up only. Mislabelled EMCI were selected on a low memory score; in part of
    # them that low performance persists although they are not impaired.
    "low_memory": {"memory": -1.8, "language": -0.5, "attention_executive": -0.5},
    # Follow-up only: truly impaired people who stay impaired.
    "persistent_mci": {"memory": -2.4, "language": -0.9, "attention_executive": -0.9},
}
# Share of truly CN, EMCI-labelled people whose low memory performance persists at
# follow-up. Chosen so that overall EMCI reversion is close to the literature (about
# 16%, Thomas et al., 2019) rather than to force any hypothesis.
FOLLOWUP_LOW_PERFORMER_P = 0.7


def _default_config() -> Config:
    return load_config(DEFAULT_CONFIG_PATH)


def _subjects(rng: np.random.Generator, n_cn: int, n_emci: int, mislabel_rate: float,
              groups: list[str], phases: list[str]) -> pd.DataFrame:
    """Draw subject-level demographics, cohort membership and latent truth."""
    cn_lab, emci_lab = groups
    rows: list[dict] = []
    for _ in range(n_cn):
        rows.append({"dx_bl": cn_lab, "phase": rng.choice(phases, p=_phase_p(phases, 0.1)),
                     "true": "CN"})
    for _ in range(n_emci):
        truth = "CN" if rng.random() < mislabel_rate else "MCI"
        rows.append({"dx_bl": emci_lab, "phase": rng.choice(phases, p=_phase_p(phases, 0.25)),
                     "true": truth})
    # Out-of-cohort subjects that the cohort filters must remove.
    rows += [{"dx_bl": cn_lab, "phase": "ADNI1", "true": "CN"} for _ in range(20)]
    rows += [{"dx_bl": "LMCI", "phase": phases[-1], "true": "MCI"} for _ in range(20)]
    rows += [{"dx_bl": "AD", "phase": phases[-1], "true": "Dementia"} for _ in range(10)]
    df = pd.DataFrame(rows)
    n = len(df)
    df["rid"] = 2000 + rng.permutation(n)
    df["age"] = np.clip(rng.normal(72, 6, n), 55, 90).round(1)
    df["male"] = rng.random(n) < 0.5
    df["edu"] = np.clip(rng.normal(16, 2.5, n), 8, 20).round()
    df["icv"] = np.where(df["male"], rng.normal(1.60e6, 1.2e5, n), rng.normal(1.40e6, 1.1e5, n))
    df["manu"] = rng.choice(MANUFACTURERS, size=n, p=MANUFACTURER_P)
    sev = rng.uniform(0.5, 1.5, n)
    sev = np.where(df["dx_bl"] == "LMCI", sev * 1.3, sev)
    sev = np.where(df["true"] == "Dementia", sev * 2.0, sev)
    df["severity"] = np.where(df["true"] == "CN", 0.0, sev)
    df["bl_date"] = pd.to_datetime("2010-06-01") + pd.to_timedelta(
        rng.integers(0, 3 * 365, n), unit="D")
    return df


def _phase_p(phases: list[str], first_p: float) -> list[float]:
    if len(phases) == 1:
        return [1.0]
    rest = (1.0 - first_p) / (len(phases) - 1)
    return [first_p] + [rest] * (len(phases) - 1)


def _volumes(rng: np.random.Generator, subj: pd.DataFrame, regions: list[str],
             extra_atrophy: np.ndarray) -> pd.DataFrame:
    """Regional volumes from age, sex, ICV, manufacturer, noise and atrophy."""
    n = len(subj)
    shared = rng.normal(size=n)
    out = {}
    for r in regions:
        mean = REGION_MEANS.get(r, 10000.0)
        atrophy = REGION_ATROPHY.get(r, 0.5)
        offset = subj["manu"].map(MANUFACTURER_OFFSET).to_numpy()
        noise = 0.4 * shared + np.sqrt(1 - 0.16) * rng.normal(size=n)
        rel = (1.0 - 0.005 * (subj["age"].to_numpy() - 72) + 0.6 * (subj["icv"] / 1.5e6 - 1)
               + 0.01 * subj["male"].to_numpy() + offset
               + REL_SD * (noise - atrophy * (subj["severity"].to_numpy() + extra_atrophy)))
        out[r] = (mean * rel).round(0)
    return pd.DataFrame(out, index=subj.index)


def _mri_table(rng: np.random.Generator, subj: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One baseline scan per subject plus a follow-up scan for about 30%."""
    c = cfg.columns
    regions = c.regions.all
    n = len(subj)
    offset = rng.normal(0, 20, n).round()
    far = rng.random(n) < 0.03
    offset[far] = rng.integers(200, 400, far.sum())
    scans = []
    base = _volumes(rng, subj, regions, np.zeros(n))
    scans.append(base.assign(_date=subj["bl_date"] + pd.to_timedelta(offset, unit="D")))
    second = rng.random(n) < 0.30
    fu = _volumes(rng, subj, regions, np.where(subj["severity"] > 0, 0.3, 0.0))
    fu = fu.assign(_date=subj["bl_date"] + pd.to_timedelta(rng.integers(350, 400, n), unit="D"))
    scans.append(fu[second])
    mri = pd.concat(scans)
    mri[c.subject_id] = subj.loc[mri.index, "rid"].to_numpy()
    mri[c.icv] = subj.loc[mri.index, "icv"].round(0).to_numpy()
    mri[c.manufacturer] = subj.loc[mri.index, "manu"].to_numpy()
    mri[c.mri_date] = mri.pop("_date").dt.strftime("%Y-%m-%d")
    m = len(mri)
    if c.mri_qc:
        mri[c.mri_qc] = rng.choice(["Pass", "Partial", "Fail"], size=m, p=[0.93, 0.03, 0.04])
    mri.loc[rng.random(m) < 0.01, c.icv] = np.nan
    for r in regions:
        mri.loc[rng.random(m) < 0.003, r] = np.nan
    cols = [c.subject_id, c.mri_date, c.manufacturer, c.icv]
    cols += [c.mri_qc] if c.mri_qc else []
    return mri[cols + regions].sort_values([c.subject_id, c.mri_date]).reset_index(drop=True)


def _followup_state(rng: np.random.Generator, true: str, dx_bl: str, cn_lab: str,
                    visit: str, low_performer: bool = False) -> tuple[str, str]:
    """Return (cognitive state, clinical diagnosis) at a follow-up visit.

    ``low_performer`` marks a truly CN, EMCI-labelled person whose low memory
    performance persists across follow-up visits.
    """
    if true == "Dementia":
        return "dementia", "Dementia"
    if true == "CN":
        if dx_bl == cn_lab:
            return ("mild", "MCI") if rng.random() < 0.05 else ("normal", "CN")
        state = "low_memory" if low_performer else "normal"
        return state, ("CN" if rng.random() < 0.55 else "MCI")
    p_dem = 0.04 if visit == "m12" else 0.10
    if rng.random() < p_dem:
        return "dementia", "Dementia"
    return "persistent_mci", ("MCI" if rng.random() < 0.9 else "CN")


def _test_scores(rng: np.random.Generator, state: str, age: float, edu: float, male: bool,
                 cfg: Config) -> dict[str, float]:
    """Draw the six neuropsych scores for one visit."""
    np_cfg = cfg.columns.neuropsych
    person = rng.normal()
    out: dict[str, float] = {}
    for domain, tests in np_cfg.domains.items():
        for t in tests:
            mean, sd, lo, hi = TEST_SPECS.get(t, (50.0, 10.0, 0, 100))
            z = STATE_Z[state][domain] + 0.5 * person + np.sqrt(0.75) * rng.normal()
            z += -0.03 * (age - 72) + 0.08 * (edu - 16) + (0.1 if not male else 0.0)
            score = mean - sd * z if t in np_cfg.higher_is_worse else mean + sd * z
            out[t] = float(np.clip(round(score), lo, hi))
    return out


def _faq(rng: np.random.Generator, state: str) -> float:
    lam = {"normal": 0.3, "mild": 1.0, "low_memory": 1.0, "impaired": 2.5,
           "persistent_mci": 3.0, "dementia": 9.0}[state]
    return float(min(30, rng.poisson(lam)))


def _clinical_table(rng: np.random.Generator, subj: pd.DataFrame, cfg: Config,
                    trait_rng: np.random.Generator) -> pd.DataFrame:
    """Baseline, m12 and (for about 70%) m24 visits per subject.

    ``trait_rng`` draws the persistent low-performer trait from its own stream, so
    changing that trait leaves the MRI volumes and baseline data unchanged.
    """
    c = cfg.columns
    cn_lab = cfg.cohort.groups[0]
    rows = []
    for _, s in subj.iterrows():
        low = bool(trait_rng.random() < FOLLOWUP_LOW_PERFORMER_P)
        bl_state = {"CN": "normal", "MCI": "impaired", "Dementia": "dementia"}[s["true"]]
        if s["true"] == "MCI" and s["dx_bl"] != "LMCI":
            bl_state = "impaired" if rng.random() < 0.6 else "mild"
        if s["true"] == "CN" and s["dx_bl"] != cn_lab:
            bl_state = "mild" if rng.random() < 0.3 else "normal"
        dx_bl_visit = {"CN": "CN", "EMCI": "MCI", "LMCI": "MCI", "AD": "Dementia"}.get(
            s["dx_bl"], s["dx_bl"])
        visits = [("bl", 0, bl_state, dx_bl_visit)]
        if rng.random() < 0.92:
            st, dx = _followup_state(rng, s["true"], s["dx_bl"], cn_lab, "m12", low)
            visits.append(("m12", int(rng.integers(380, 420)), st, dx))
        if rng.random() < 0.70:
            st, dx = _followup_state(rng, s["true"], s["dx_bl"], cn_lab, "m24", low)
            visits.append(("m24", int(rng.integers(690, 725)), st, dx))
        for code, days, state, dx in visits:
            age_v = s["age"] + days / 365.25
            row = {
                c.subject_id: s["rid"], c.visit_code: code,
                c.visit_date: (s["bl_date"] + pd.Timedelta(days=days)).strftime("%Y-%m-%d"),
                c.phase: s["phase"], c.baseline_dx: s["dx_bl"], c.followup_dx: dx,
                c.age: s["age"], c.sex: "Male" if s["male"] else "Female",
                c.education: s["edu"],
                **_test_scores(rng, state, age_v, s["edu"], bool(s["male"]), cfg),
                c.faq: _faq(rng, state),
            }
            row.update(_forbidden_scores(rng, s["dx_bl"], cn_lab, c.forbidden_features))
            if c.true_label:
                row[c.true_label] = s["true"]
            rows.append(row)
    clin = pd.DataFrame(rows)
    _add_missingness(rng, clin, cfg)
    return clin.sort_values([c.subject_id, c.visit_date]).reset_index(drop=True)


def _forbidden_scores(rng: np.random.Generator, dx_bl: str, cn_lab: str,
                      names: list[str]) -> dict[str, float]:
    """Label-defining scores present in the data but never used as features."""
    out = {}
    for name in names:
        if name == "LDELTOTAL":
            out[name] = float(np.clip(round(rng.normal(13, 3) if dx_bl == cn_lab
                                            else rng.normal(8, 1.5)), 0, 25))
        elif name == "MMSE":
            out[name] = float(np.clip(round(rng.normal(29 if dx_bl == cn_lab else 27.5, 1)),
                                      0, 30))
        else:
            out[name] = float(rng.choice([0.0, 0.5]))
    return out


def _add_missingness(rng: np.random.Generator, clin: pd.DataFrame, cfg: Config) -> None:
    """About 10% of follow-up visits lack at least one test or FAQ."""
    c = cfg.columns
    tests = [*c.neuropsych.all_tests, c.faq]
    is_fu = clin[c.visit_code] != c.baseline_visit_code
    for col in tests:
        p = np.where(is_fu, 0.015, 0.01)
        clin.loc[rng.random(len(clin)) < p, col] = np.nan
    clin.loc[(rng.random(len(clin)) < 0.02) & is_fu, c.followup_dx] = np.nan


def make_synthetic(seed: int = 2209, n_cn: int = 300, n_emci: int = 310,
                   mislabel_rate: float = 0.45, cfg: Config | None = None
                   ) -> dict[str, pd.DataFrame]:
    """Generate ADNI-like clinical and MRI tables with known truth.

    Args:
        seed: random seed.
        n_cn: number of in-cohort CN subjects.
        n_emci: number of in-cohort subjects labelled EMCI.
        mislabel_rate: probability that an EMCI-labelled subject is truly CN.
        cfg: configuration supplying column names; defaults to config/default.yaml.

    Returns:
        A dict with keys "clinical" and "mri" holding DataFrames whose column
        names follow ``cfg.columns``.
    """
    cfg = cfg or _default_config()
    rng = np.random.default_rng(seed)
    trait_rng = np.random.default_rng([seed, 1])
    mri_rng = np.random.default_rng([seed, 2])  # MRI independent of follow-up settings
    subj = _subjects(rng, n_cn, n_emci, mislabel_rate, cfg.cohort.groups, cfg.cohort.phases)
    return {"clinical": _clinical_table(rng, subj, cfg, trait_rng),
            "mri": _mri_table(mri_rng, subj, cfg)}


def write_synthetic(out_dir: str | Path, cfg: Config | None = None, **kwargs) -> list[Path]:
    """Generate synthetic tables and write them as CSV files named per ``cfg.tables``."""
    cfg = cfg or _default_config()
    tables = make_synthetic(cfg=cfg, **kwargs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / cfg.tables.clinical, out / cfg.tables.mri]
    tables["clinical"].to_csv(paths[0], index=False)
    tables["mri"].to_csv(paths[1], index=False)
    return paths
