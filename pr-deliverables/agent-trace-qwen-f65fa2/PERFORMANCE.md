# SWE-agent trace replay — Qwen

Trace: `django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u` / `django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u.8qa84d2e`, 24 assistant turns. Original assistant/tool history is preserved in the request prompts; Qwen regenerates each current assistant response. No seed or shuffle is used, prefix caching is enabled, and model loading is excluded from turn timings.

| Mode | Output tokens | Generation seconds | tok/s | AL |
|---|---:|---:|---:|---:|
| N | 3713 | 32.513 | 114.20 | 1.880 |
| L | 3761 | 30.041 | 125.19 | 2.099 |
| S | 3815 | 29.397 | 129.77 | 2.234 |

- L/N throughput: +9.63%
- S/L throughput: +3.66%
- S/N throughput: +13.64%
- Outputs are unseeded and may differ; this is a performance replay, not an exact-output comparison.

## Per-turn throughput

| Turn | Prompt tokens | N tok/s | L tok/s | S tok/s |
|---:|---:|---:|---:|---:|
| 0 | 636 | 179.64 | 205.57 | 215.75 |
| 1 | 752 | 229.93 | 190.72 | 199.00 |
| 2 | 1133 | 176.06 | 193.75 | 179.22 |
| 3 | 1340 | 203.64 | 206.16 | 206.45 |
| 4 | 1459 | 200.16 | 217.54 | 271.51 |
| 5 | 2093 | 184.72 | 221.95 | 223.39 |
| 6 | 2896 | 189.56 | 205.50 | 194.07 |
| 7 | 2977 | 248.03 | 271.49 | 267.30 |
| 8 | 3776 | 127.77 | 139.38 | 150.28 |
| 9 | 4551 | 128.40 | 138.29 | 144.56 |
| 10 | 5810 | 94.87 | 105.38 | 232.05 |
| 11 | 6320 | 96.34 | 102.66 | 108.05 |
| 12 | 6424 | 102.19 | 103.18 | 97.68 |
| 13 | 6859 | 102.25 | 122.76 | 119.90 |
| 14 | 6999 | 109.11 | 154.23 | 121.17 |
| 15 | 7912 | 79.12 | 100.18 | 88.50 |
| 16 | 8040 | 108.37 | 104.88 | 108.55 |
| 17 | 8819 | 68.78 | 80.49 | 90.66 |
| 18 | 8987 | 73.31 | 76.66 | 74.21 |
| 19 | 9747 | 67.80 | 118.99 | 82.11 |
| 20 | 10394 | 70.00 | 108.35 | 71.19 |
| 21 | 10572 | 73.34 | 71.64 | 80.85 |
| 22 | 12108 | 54.73 | 58.45 | 58.55 |
| 23 | 12167 | 54.44 | 62.50 | 63.52 |
