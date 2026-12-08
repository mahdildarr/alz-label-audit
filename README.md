# alz-label-audit

## Overview

In ADNI, early mild cognitive impairment (EMCI) labels rest largely on a single
memory test, so some EMCI participants are likely cognitively normal. This tool
flags EMCI labels that are probably wrong using MRI-derived regional brain
volumes. Two independent criteria must agree ("double confirmation"). Flagged
participants are down-weighted in later models. They are never removed and
never relabelled. The flags are then validated against follow-up cognition, and
the tool checks that down-weighting does not reduce CN vs EMCI discrimination.

Hypotheses:

- **H1**: double-confirmed flagged EMCI participants revert to normal cognition
  more often than unflagged EMCI participants (adjusted OR > 1).
- **H2**: double confirmation is more precise (higher reversion rate among
  flagged participants, a PPV proxy) than either criterion alone.
- **H3**: the weighted model M3 is non-inferior to the unweighted model M0 in
  test AUC: the lower bound of the 95% CI of (AUC_M3 - AUC_M0) is above -0.03.

## Method

1. **Cohort.** Baseline visits of ADNIGO/ADNI2 participants with baseline
   diagnosis CN or EMCI. Each baseline visit is matched to the nearest MRI scan
   within 182 days. Rows failing FreeSurfer QC, or missing ICV, a region or a
   covariate, are dropped. A flow table records the numbers at each step.
   Label-defining scores (Logical Memory II, MMSE, CDR) are dropped at load time
   and are never used as features.
2. **Normative model.** For each region, `volume ~ age + sex + ICV + manufacturer`
   is fitted by OLS on CN only. W = (observed - predicted) / residual SD. CN W-scores
   are out-of-sample (5-fold cross-fitting). A held-out 20% of CN is never used
   for fitting and serves to check calibration (mean 0, SD 1, no age trend).
3. **Criterion 1 (model-based).** Logistic regression on the W-scores of the
   non-hippocampal regions, run with 10 repeats of stratified 5-fold CV.
   Out-of-fold probabilities go into binary confident learning (Northcutt et
   al., 2021): a sample is a label issue if P(other class) >= that class's mean
   self-confidence and P(other class) > P(given label). A sample is flagged when
   this happens in at least 50% of repeats.
4. **Criterion 2 (hippocampus).** An EMCI-labelled participant whose hippocampus
   W-score is above 0 (no atrophy relative to CN norms) is flagged. CN are never
   flagged by this criterion.
5. **Double confirmation and weighting.** Double = criterion 1 AND criterion 2,
   so only EMCI can be double-flagged. A down-weighted participant gets
   weight max(0.1, mean out-of-fold probability of their own label); everyone
   else keeps weight 1. The four models are M0 (no down-weighting), M1
   (criterion 1 flags), M2 (criterion 2 flags) and M3 (double-confirmed only,
   the proposed model).
6. **Validation outcome.** Reversion to normal follows Jak/Bondi criteria. Norms
   for the six tests are regressed on age, sex and education in robust CN
   (baseline CN whose every follow-up diagnosis is CN). At the earliest
   follow-up visit 12-24 months after baseline that has all six tests and FAQ,
   a participant counts as MCI if any of these hold: two impaired tests
   (z < -1) in one domain, at least one impaired test in each of the three
   domains, or FAQ > 5. Reversion = not demented and not MCI. Participants
   without an eligible visit are excluded from H1/H2 and counted in the flow
   table.
7. **Analyses.**
   - H1: logistic regression `reversion ~ double_flag + age + sex + education`,
     run on EMCI with out-of-fold flags. Firth regression is used if any group
     has fewer than 10 reverted events, with Fisher's exact test alongside.
   - H2: reversion rates per flag set, with bootstrap CIs for the
     double-minus-single differences.
   - H3: subject-level stratified 80/20 split. The normative model, both
     criteria and the weights use the training split only. M0-M3 are compared
     on the untouched test split with paired DeLong tests.
   - Sensitivity: H1 and H2 are re-run with the hippocampus threshold at
     -0.5, 0 and +0.5.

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

`labelaudit run` writes aggregate results only to `outputs/`:

| File | Content |
| --- | --- |
| `flow_table.md` | CN / EMCI counts after each selection and QC step |
| `normative_check.md` | Held-out CN W calibration, overall and per manufacturer |
| `flags_summary.md` | Flag counts, overlap (Jaccard), mean weights; true precision on synthetic data |
| `h1.md` | Reversion rates, adjusted OR, Fisher's exact test |
| `h2.md` | Reversion rate per flag set and bootstrap differences |
| `h3.md` | Test AUC of M0-M3, DeLong differences, non-inferiority verdict |
| `sensitivity.md` | Flag counts, H1 and H2 per hippocampus threshold |
| `summary.md` | One-page summary |
| `figures/` | Held-out CN W distributions, hippocampus W by label, ROC M0 vs M3 |
| `tables/` | CSV copies of the aggregate tables (gitignored by the CSV rule) |

The only subject-level table, `outputs/subject_level/audit_table.csv`, is
gitignored and must not be shared.

## Example results (synthetic data)

**These results come from simulated data generated by `labelaudit synth`, not
from ADNI.** They show that the pipeline runs end to end and behaves as designed
when the truth is known. They are not evidence about real EMCI labels.

The simulation has 300 CN and 310 EMCI-labelled participants. Each EMCI label is
wrong (the person is truly CN) with probability 0.45. Follow-up cognition is
simulated so that overall EMCI reversion is in the range reported in the
literature (about 16%, Thomas et al., 2019). Reproduce with:

```bash
labelaudit synth --out data/synthetic
labelaudit run --data data/synthetic --config config/default.yaml
```

| Quantity | Result |
| --- | --- |
| Analysis cohort after QC | 274 CN, 267 EMCI (250 EMCI with an eligible follow-up visit) |
| Flagged: criterion 1 / criterion 2 / double confirmation (EMCI) | 78 / 76 / 39 |
| True precision (share truly CN): criterion 1 / criterion 2 / double | 0.718 / 0.711 / 0.821 |
| H1 reversion: double-flagged vs unflagged | 40.5% (15/37) vs 16.0% (34/213) |
| H1 adjusted OR (age, sex, education) | 3.59, 95% CI 1.67 to 7.70 |
| H2 reversion rate: double / criterion 1 / criterion 2 | 0.405 / 0.297 / 0.268 |
| H2 double minus criterion 1; double minus criterion 2 | 0.108 (95% CI 0.002 to 0.222); 0.138 (0.040 to 0.245) |
| H3 test AUC: M0 / M3 | 0.645 / 0.635 |
| H3 AUC_M3 - AUC_M0 | -0.010, 95% CI -0.021 to 0.000; non-inferior at margin -0.03 |

In this simulation, H1 holds and H2 holds narrowly: the lower bound against
criterion 1 is only just above 0. M3 is non-inferior to M0, although its AUC is
slightly lower. Full tables are in [`outputs/`](outputs/), starting with
[`outputs/summary.md`](outputs/summary.md).

**Hippocampus W-score by baseline label.** The dashed line is the criterion 2
threshold; EMCI-labelled participants to its right are flagged.

![Hippocampus W by baseline label](outputs/figures/hippocampus_w_by_label.png)

**Test-set ROC curves of the unweighted model M0 and the weighted model M3.**

![ROC curves of M0 and M3](outputs/figures/roc_m0_m3.png)

**Normative model calibration in held-out CN.** The W-scores of CN never used for
fitting are compared with the N(0, 1) target (dashed line).

![Held-out CN W-score distributions](outputs/figures/w_heldout_cn.png)

## Configuration

All column names and parameters are in `config/default.yaml`: cohort phases and
groups, the matching window, column names, regions, the test domains,
normative covariates, CV folds and repeats, the flag majority, the hippocampus
threshold, the weight floor, the follow-up window, Jak/Bondi cutoffs, the H3
test fraction and margin, the sensitivity thresholds, the number of bootstrap
resamples and the Firth event threshold. The configuration is validated when
loaded (for example, the hippocampus may not appear among the criterion 1
regions).

## Limitations

- Both criteria come from the same MRI scan and the same normative model, so
  they are not fully independent. Shared measurement error or scanner effects
  can make them agree more than independent evidence would.
- Reversion is a proxy for a wrong label. Some truly impaired people fluctuate
  and test normal at follow-up, and some mislabelled people test abnormal by
  chance.
- The held-out CN sample used to check calibration is small. With about 35-55
  held-out CN, the standard error of the mean W-score is about 0.14-0.17, so the
  mean can miss the 0 +/- 0.1 target through sampling error alone. Read the
  target together with the 95% CI reported in `normative_check.md`. On
  simulated data with 3000 CN (about 525 held out), every region meets the
  target, which the test suite checks.
- Results on synthetic data show that the code behaves as designed. They do not
  replace results on real data.

## Citation

[CITATION PLACEHOLDER]

## Acknowledgements

Developed as part of a TÜBİTAK 2209-A research proposal.

[ADNI ACKNOWLEDGEMENT PLACEHOLDER: insert the exact wording required by the
ADNI Data Use Agreement and publication policy.]

## License

MIT. See `LICENSE`.
