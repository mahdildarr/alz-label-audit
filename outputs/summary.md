# Summary

Data directory: `data/synthetic`. Run time: 0.6 s.

## Cohort

- Analysis cohort after QC: 269 CN, 278 EMCI.

- EMCI with an eligible follow-up visit (H1/H2 sample): 256.

## Normative model (held-out CN)

- Regions meeting the mean target: 3/7; SD target: 3/7; no significant age correlation: 6/7. See normative_check.md.

## Flags

- Criterion 1: 78 EMCI and 64 CN flagged.

- Criterion 2: 90 EMCI flagged.

- Double-confirmed: 47; Jaccard overlap among EMCI 0.388.

## H1

- Reversion: flagged 0.773 (34/44) vs unflagged 0.344 (73/212).

- Adjusted OR (logistic) 6.423, 95% CI 2.965 to 13.914, p = 2.40e-06. H1 supported (criterion: lower CI bound above 1).

## H2

- Reversion rate (PPV proxy): double 0.773, criterion 1 0.685, criterion 2 0.671.

- Double - criterion 1 (any): 0.088, 95% CI -0.001 to 0.188.

- Double - criterion 2 (any): 0.102, 95% CI 0.011 to 0.205.

- H2 not supported (criterion: both lower CI bounds above 0).

## H3

- Test AUC: M0 0.654, M1 0.663, M2 0.659, M3 0.661.

- AUC_M3 - AUC_M0 = 0.007, 95% CI -0.006 to 0.019; margin -0.030. Verdict: **non-inferior**.

## Sensitivity (hippocampus threshold)

| threshold | n_crit2 | n_double | h1_or | h1_or_ci_low | h1_or_ci_high | h2_rate_double | h2_diff_vs_crit1 | h2_diff_vs_crit2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -0.500 | 141 | 61 | 5.905 | 3.019 | 11.551 | 0.741 | 0.056 | 0.173 |
| 0.000 | 90 | 47 | 6.423 | 2.965 | 13.914 | 0.773 | 0.088 | 0.102 |
| 0.500 | 56 | 30 | 14.756 | 4.268 | 51.010 | 0.893 | 0.208 | 0.128 |

## Synthetic data only: true precision

- All EMCI-labelled (base rate): 0.388, Criterion 1 (any): 0.718, Criterion 2 (any): 0.689, Double confirmation: 0.809.

## Files

flow_table.md, normative_check.md, flags_summary.md, h1.md, h2.md, h3.md, sensitivity.md; figures/; tables/ (CSV copies).
