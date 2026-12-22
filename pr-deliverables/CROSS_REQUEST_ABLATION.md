# Cross-request history ablation: G0 versus G3

Eight measurement prompts and eight disjoint same-domain history prompts; one measurement wave, 1 completed seed(s). History construction and warmup are excluded from measurement time. Routing statistics reset before history and continue normally during measurement; this is not a frozen-statistics or read-only-snapshot experiment.

The experiment was paused by the user after seed 91000 completed; seed 291000 was stopped before producing a result JSON. This is a single-seed exploratory result. G3/G0 is -1.07% for Blazedit, -1.98% for Coding, and +4.02% for RAG, so it does not establish a repeatable cross-request benefit. The isolated RAG increase also has lower G3 acceptance length than G0 and different output volume, so it must not be presented as independent-prompt generalization. The local run did trigger local suffix candidates and recorded zero corpus-source observations.

| Seed | Dataset | N tok/s | L tok/s | G0 tok/s | G3 tok/s | L/N | G0/N | G3/G0 | G3/L |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 91000 | blazedit | 703.69 | 759.46 | 734.38 | 726.49 | +7.93% | +4.36% | -1.07% | -4.34% |
| 91000 | speed_coding | 962.99 | 955.88 | 952.24 | 933.39 | -0.74% | -1.12% | -1.98% | -2.35% |
| 91000 | speed_rag | 443.95 | 419.16 | 422.40 | 439.36 | -5.59% | -4.86% | +4.02% | +4.82% |

## Mean paired deltas across completed seeds

| Dataset | L/N | G0/N | G3/G0 | G3/L |
|---|---:|---:|---:|---:|
| blazedit | +7.93% | +4.36% | -1.07% | -4.34% |
| speed_coding | -0.74% | -1.12% | -1.98% | -2.35% |
| speed_rag | -5.59% | -4.86% | +4.02% | +4.82% |

## Acceptance length

| Seed | Dataset | N AL | L AL | G0 AL | G3 AL |
|---:|---|---:|---:|---:|---:|
| 91000 | blazedit | 5.894 | 6.948 | 6.633 | 6.463 |
| 91000 | speed_coding | 4.734 | 4.560 | 4.511 | 4.308 |
| 91000 | speed_rag | 2.105 | 2.070 | 2.064 | 2.007 |

## Output tokens and elapsed seconds

| Seed | Dataset | N | L | G0 | G3 |
|---:|---|---:|---:|---:|---:|
| 91000 | blazedit | 3072 / 4.366 | 3072 / 4.045 | 3072 / 4.183 | 3072 / 4.229 |
| 91000 | speed_coding | 3058 / 3.176 | 3072 / 3.214 | 3072 / 3.226 | 3072 / 3.291 |
| 91000 | speed_rag | 1622 / 3.654 | 1617 / 3.858 | 1617 / 3.828 | 1633 / 3.717 |
