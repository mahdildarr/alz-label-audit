# Flag summary

| quantity | value |
| --- | --- |
| Criterion 1 flags, CN-labelled | 69.000 |
| Criterion 1 flags, EMCI-labelled | 78.000 |
| Criterion 2 flags, EMCI-labelled (CN never flagged) | 76.000 |
| Double-confirmed (both criteria, EMCI only) | 39.000 |
| Overlap among EMCI: n flagged by both | 39.000 |
| Overlap among EMCI: Jaccard index | 0.339 |
| EMCI-labelled total | 267.000 |
| CN-labelled total | 274.000 |
| Mean weight of down-weighted people, M1 | 0.354 |
| Mean weight of down-weighted people, M2 | 0.440 |
| Mean weight of down-weighted people, M3 | 0.317 |

## Synthetic data only: true precision against the known truth

Precision = share of flagged EMCI-labelled people who are truly CN.

| group | n | truly_cn | precision | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| All EMCI-labelled (base rate) | 267 | 109 | 0.408 | 0.351 | 0.468 |
| Criterion 1 (any) | 78 | 56 | 0.718 | 0.610 | 0.806 |
| Criterion 2 (any) | 76 | 54 | 0.711 | 0.600 | 0.800 |
| Double confirmation | 39 | 32 | 0.821 | 0.673 | 0.910 |
