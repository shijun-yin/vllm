# Cross-request history ablation: G0 versus G3

Eight measurement prompts and eight disjoint same-domain history prompts; one measurement wave, 2 completed seed(s). History construction and warmup are excluded from measurement time. Routing statistics reset before history and continue normally during measurement; this is not a frozen-statistics or read-only-snapshot experiment.

Both seeds completed. G3/G0 is negative in 5/6 dataset-seed pairs; only seed 91000 RAG is positive (+4.02%), while seed 291000 RAG is -2.53%. The two-seed mean of +0.74% for RAG is therefore not stable evidence of cross-request generalization. G3 acceptance length is lower than G0 in 5/6 pairs. These results do not support expanding the PR claim beyond repeated-request reuse. The local runs triggered local suffix candidates and recorded zero corpus-source observations.

| Seed | Dataset | N tok/s | L tok/s | G0 tok/s | G3 tok/s | L/N | G0/N | G3/G0 | G3/L |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 91000 | blazedit | 703.69 | 759.46 | 734.38 | 726.49 | +7.93% | +4.36% | -1.07% | -4.34% |
| 91000 | speed_coding | 962.99 | 955.88 | 952.24 | 933.39 | -0.74% | -1.12% | -1.98% | -2.35% |
| 91000 | speed_rag | 443.95 | 419.16 | 422.40 | 439.36 | -5.59% | -4.86% | +4.02% | +4.82% |
| 291000 | blazedit | 825.41 | 819.84 | 851.72 | 778.72 | -0.68% | +3.19% | -8.57% | -5.01% |
| 291000 | speed_coding | 974.37 | 912.71 | 911.71 | 910.40 | -6.33% | -6.43% | -0.14% | -0.25% |
| 291000 | speed_rag | 425.60 | 445.45 | 437.28 | 426.20 | +4.66% | +2.74% | -2.53% | -4.32% |

## Mean paired deltas across completed seeds

| Dataset | L/N | G0/N | G3/G0 | G3/L |
|---|---:|---:|---:|---:|
| blazedit | +3.63% | +3.77% | -4.82% | -4.68% |
| speed_coding | -3.53% | -3.77% | -1.06% | -1.30% |
| speed_rag | -0.46% | -1.06% | +0.74% | +0.25% |

## Acceptance length

| Seed | Dataset | N AL | L AL | G0 AL | G3 AL |
|---:|---|---:|---:|---:|---:|
| 91000 | blazedit | 5.894 | 6.948 | 6.633 | 6.463 |
| 91000 | speed_coding | 4.734 | 4.560 | 4.511 | 4.308 |
| 91000 | speed_rag | 2.105 | 2.070 | 2.064 | 2.007 |
| 291000 | blazedit | 7.182 | 7.624 | 7.807 | 7.756 |
| 291000 | speed_coding | 4.494 | 4.465 | 4.348 | 4.413 |
| 291000 | speed_rag | 1.903 | 1.961 | 1.961 | 1.948 |

## Output tokens and elapsed seconds

| Seed | Dataset | N | L | G0 | G3 |
|---:|---|---:|---:|---:|---:|
| 91000 | blazedit | 3072 / 4.366 | 3072 / 4.045 | 3072 / 4.183 | 3072 / 4.229 |
| 91000 | speed_coding | 3058 / 3.176 | 3072 / 3.214 | 3072 / 3.226 | 3072 / 3.291 |
| 91000 | speed_rag | 1622 / 3.654 | 1617 / 3.858 | 1617 / 3.828 | 1633 / 3.717 |
| 291000 | blazedit | 3072 / 3.722 | 3072 / 3.747 | 3072 / 3.607 | 3072 / 3.945 |
| 291000 | speed_coding | 3055 / 3.135 | 3064 / 3.357 | 3064 / 3.361 | 3072 / 3.374 |
| 291000 | speed_rag | 1678 / 3.943 | 1738 / 3.902 | 1738 / 3.975 | 1738 / 4.078 |
