# SWE-agent trace replay — Qwen

Trace: `django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u` / `django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u.8qa84d2e`, 24 assistant turns. Original assistant/tool history is preserved in the request prompts; Qwen regenerates each current assistant response. No seed or shuffle is used, prefix caching is enabled, and model loading is excluded from turn timings.

| Mode | Output tokens | Generation seconds | tok/s | AL |
|---|---:|---:|---:|---:|
| N | 3713 | 33.537 | 110.72 | 1.875 |
| L | 3761 | 31.722 | 118.56 | 2.097 |
| S | 3815 | 31.666 | 120.47 | 2.235 |

- L/N throughput: +7.09%
- S/L throughput: +1.61%
- S/N throughput: +8.82%
- Outputs are unseeded and may differ; this is a performance replay, not an exact-output comparison.

## Per-turn throughput

| Turn | Prompt tokens | N tok/s | L tok/s | S tok/s |
|---:|---:|---:|---:|---:|
| 0 | 636 | 172.92 | 198.58 | 163.36 |
| 1 | 752 | 232.12 | 175.76 | 183.52 |
| 2 | 1133 | 164.98 | 184.58 | 158.24 |
| 3 | 1340 | 193.62 | 205.34 | 197.10 |
| 4 | 1459 | 188.86 | 215.87 | 256.91 |
| 5 | 2093 | 172.28 | 223.32 | 207.52 |
| 6 | 2896 | 181.22 | 204.96 | 175.56 |
| 7 | 2977 | 233.90 | 269.66 | 294.71 |
| 8 | 3776 | 118.42 | 139.39 | 162.78 |
| 9 | 4551 | 129.55 | 133.26 | 140.75 |
| 10 | 5810 | 91.64 | 100.84 | 220.42 |
| 11 | 6320 | 87.47 | 98.53 | 105.42 |
| 12 | 6424 | 97.48 | 101.25 | 91.36 |
| 13 | 6859 | 101.16 | 122.14 | 114.52 |
| 14 | 6999 | 106.07 | 144.65 | 116.85 |
| 15 | 7912 | 78.28 | 93.21 | 88.25 |
| 16 | 8040 | 101.63 | 97.41 | 102.75 |
| 17 | 8819 | 64.52 | 73.91 | 82.22 |
| 18 | 8987 | 70.28 | 69.58 | 67.10 |
| 19 | 9747 | 68.61 | 102.67 | 77.75 |
| 20 | 10394 | 70.64 | 92.85 | 67.31 |
| 21 | 10572 | 71.52 | 69.28 | 77.03 |
| 22 | 12108 | 53.68 | 53.83 | 54.21 |
| 23 | 12167 | 52.76 | 57.38 | 59.32 |
