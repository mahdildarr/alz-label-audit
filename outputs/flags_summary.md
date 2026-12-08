# Flag summary

| quantity | value |
| --- | --- |
| Criterion 1 flags, CN-labelled | 64.000 |
| Criterion 1 flags, EMCI-labelled | 78.000 |
| Criterion 2 flags, EMCI-labelled (CN never flagged) | 90.000 |
| Double-confirmed (both criteria, EMCI only) | 47.000 |
| Overlap among EMCI: n flagged by both | 47.000 |
| Overlap among EMCI: Jaccard index | 0.388 |
| EMCI-labelled total | 278.000 |
| CN-labelled total | 269.000 |
| Mean weight of down-weighted people, M1 | 0.342 |
| Mean weight of down-weighted people, M2 | 0.456 |
| Mean weight of down-weighted people, M3 | 0.329 |

## Synthetic data only: true precision against the known truth

Precision = share of flagged EMCI-labelled people who are truly CN.

| group | n | truly_cn | precision | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| All EMCI-labelled (base rate) | 278 | 108 | 0.388 | 0.333 | 0.447 |
| Criterion 1 (any) | 78 | 56 | 0.718 | 0.610 | 0.806 |
| Criterion 2 (any) | 90 | 62 | 0.689 | 0.587 | 0.775 |
| Double confirmation | 47 | 38 | 0.809 | 0.675 | 0.896 |
