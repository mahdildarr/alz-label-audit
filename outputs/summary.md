# Summary

Data directory: `data/synthetic`. Run time: 0.7 s.

## Cohort

- Analysis cohort after QC: 274 CN, 267 EMCI.

- EMCI with an eligible follow-up visit (H1/H2 sample): 250.

## Normative model (held-out CN)

- Regions meeting the mean target: 5/7; SD target: 4/7; no significant age correlation: 7/7. See normative_check.md.

## Flags

- Criterion 1: 78 EMCI and 69 CN flagged.

- Criterion 2: 76 EMCI flagged.

- Double-confirmed: 39; Jaccard overlap among EMCI 0.339.

## H1

- Reversion: flagged 0.405 (15/37) vs unflagged 0.160 (34/213).

- Adjusted OR (logistic) 3.585, 95% CI 1.669 to 7.702, p = 0.001. H1 supported (criterion: lower CI bound above 1).

## H2

- Reversion rate (PPV proxy): double 0.405, criterion 1 0.297, criterion 2 0.268.

- Double - criterion 1 (any): 0.108, 95% CI 0.002 to 0.222.

- Double - criterion 2 (any): 0.138, 95% CI 0.040 to 0.245.

- H2 supported (criterion: both lower CI bounds above 0).

## H3

- Test AUC: M0 0.645, M1 0.660, M2 0.630, M3 0.635.

- AUC_M3 - AUC_M0 = -0.010, 95% CI -0.021 to 4.93e-04; margin -0.030. Verdict: **non-inferior**.

## Sensitivity (hippocampus threshold)

| threshold | n_crit2 | n_double | h1_or | h1_or_ci_low | h1_or_ci_high | h2_rate_double | h2_diff_vs_crit1 | h2_diff_vs_crit2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -0.500 | 115 | 51 | 3.375 | 1.656 | 6.880 | 0.375 | 0.078 | 0.136 |
| 0.000 | 76 | 39 | 3.585 | 1.669 | 7.702 | 0.405 | 0.108 | 0.138 |
| 0.500 | 49 | 26 | 4.133 | 1.693 | 10.090 | 0.458 | 0.161 | 0.197 |

## Synthetic data only: true precision

- All EMCI-labelled (base rate): 0.408, Criterion 1 (any): 0.718, Criterion 2 (any): 0.711, Double confirmation: 0.821.

## Files

flow_table.md, normative_check.md, flags_summary.md, h1.md, h2.md, h3.md, sensitivity.md; figures/; tables/ (CSV copies).
