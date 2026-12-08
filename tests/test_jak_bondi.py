"""Hand-made cases for the Jak/Bondi rules and the reversion outcome."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from labelaudit.jak_bondi import classify_mci, reversion_outcome, robust_cn_ids
from labelaudit.normative import NormativeModel

TESTS = ["AVDEL30MIN", "AVDELTOT", "BNTTOTAL", "CATANIMSC", "TRAASCOR", "TRABSCOR"]


def _z(**over):
    row = dict.fromkeys(TESTS, 0.0)
    row.update(over)
    return row


@pytest.mark.parametrize("row, faq, rule", [
    (_z(AVDEL30MIN=-1.5, AVDELTOT=-1.2), 0, "rule_two_in_domain"),
    (_z(BNTTOTAL=-1.1, CATANIMSC=-2.0), 0, "rule_two_in_domain"),
    (_z(TRAASCOR=-1.1, TRABSCOR=-1.3), 0, "rule_two_in_domain"),
    (_z(AVDEL30MIN=-1.5, BNTTOTAL=-1.5, TRABSCOR=-1.5), 0, "rule_each_domain"),
    (_z(), 6, "rule_faq"),
])
def test_each_mci_rule(cfg, row, faq, rule):
    out = classify_mci(pd.DataFrame([row]), pd.Series([faq]), cfg)
    assert out[rule].item()
    assert out["mci"].item()


@pytest.mark.parametrize("row, faq", [
    (_z(AVDEL30MIN=-1.5), 0),                       # one impaired test only
    (_z(AVDEL30MIN=-1.5, BNTTOTAL=-1.5), 0),        # two domains, one test each
    (_z(AVDEL30MIN=-1.0, AVDELTOT=-1.0), 0),        # exactly -1 SD is not impaired
    (_z(), 5),                                      # FAQ at cutoff is not impaired
])
def test_not_mci(cfg, row, faq):
    assert not classify_mci(pd.DataFrame([row]), pd.Series([faq]), cfg)["mci"].item()


def _flat_norms():
    """Norms with mean 10 and SD 1 for every test, no demographic effects."""
    levels = {"sex": ["Female", "Male"]}
    return {t: NormativeModel(["age", "sex", "education"], levels,
                              {t: np.array([10.0, 0.0, 0.0, 0.0])}, {t: 1.0}) for t in TESTS}


def test_reversion_outcome_cases(cfg):
    bl = pd.DataFrame({"subject_id": [1, 2, 3, 4, 5],
                       "visit_date": pd.to_datetime(["2012-01-01"] * 5),
                       "age": [70.0] * 5})
    base = {"sex": "Male", "education": 16.0, "baseline_dx": "EMCI", "FAQ": 0.0}
    normal = dict.fromkeys(TESTS, 10.0)
    memory_bad = {**normal, "AVDEL30MIN": 8.0, "AVDELTOT": 8.0}
    rows = [
        # 1: normal at 13 months -> reverts
        {"subject_id": 1, "visit_code": "m12", "visit_date": "2013-02-01", "dx": "CN", **normal},
        # 2: memory impaired at 13 months -> MCI, no reversion
        {"subject_id": 2, "visit_code": "m12", "visit_date": "2013-02-01", "dx": "MCI",
         **memory_bad},
        # 3: demented with normal scores -> 0
        {"subject_id": 3, "visit_code": "m12", "visit_date": "2013-02-01", "dx": "Dementia",
         **normal},
        # 4: m12 incomplete, m24 complete and normal -> earliest complete is m24 -> reverts
        {"subject_id": 4, "visit_code": "m12", "visit_date": "2013-02-01", "dx": "MCI",
         **{**memory_bad, "BNTTOTAL": np.nan}},
        {"subject_id": 4, "visit_code": "m24", "visit_date": "2013-12-15", "dx": "CN", **normal},
        # 5: only visit outside the window -> not eligible
        {"subject_id": 5, "visit_code": "m06", "visit_date": "2012-07-01", "dx": "CN", **normal},
    ]
    visits = pd.DataFrame([{**base, **r} for r in rows])
    visits["visit_date"] = pd.to_datetime(visits["visit_date"])
    visits["age"] = 70.0
    out = reversion_outcome(bl, visits, cfg, norms=_flat_norms()).set_index("subject_id")
    assert out.loc[1, "reversion"] == 1
    assert out.loc[2, "reversion"] == 0
    assert out.loc[3, "reversion"] == 0
    assert out.loc[4, "reversion"] == 1 and out.loc[4, "months"] > 20
    assert not out.loc[5, "eligible"] and np.isnan(out.loc[5, "reversion"])


def test_trails_sign_flip(cfg):
    from labelaudit.jak_bondi import z_scores
    df = pd.DataFrame([{**dict.fromkeys(TESTS, 10.0), "TRABSCOR": 12.0, "age": 70.0,
                        "sex": "Male", "education": 16.0}])
    z = z_scores(_flat_norms(), df, cfg)
    assert z["TRABSCOR"].item() == pytest.approx(-2.0)


def test_robust_cn_excludes_progressors(cfg):
    v = pd.DataFrame({
        "subject_id": [1, 1, 2, 2, 3],
        "baseline_dx": ["CN"] * 5,
        "visit_code": ["bl", "m12", "bl", "m12", "bl"],
        "dx": ["CN", "CN", "CN", "MCI", "CN"],
    })
    assert robust_cn_ids(v, cfg).tolist() == [1]


def test_synthetic_reversion_tracks_truth(cfg, synth):
    from labelaudit.qc import prepare_cohort
    cohort = prepare_cohort(synth, cfg)
    out = reversion_outcome(cohort.baseline, cohort.visits, cfg)
    df = cohort.baseline.merge(out, on="subject_id")
    emci = df[(df["label"] == 1) & df["eligible"]]
    by_truth = emci.groupby("true_label")["reversion"].mean()
    assert by_truth["CN"] > by_truth["MCI"] + 0.3
