# Full-dataset no-seed Qwen N/L/S performance

Each of the 21 Blazedit, 70 Coding, and 63 RAG prompts is executed once in original dataset order. No request or engine seed is set, and no dataset shuffle, warmup wave, or repeated hot wave is used. Model loading is excluded; first-request runtime work is included. N is native DFlash, L is request-local splice, and S is full splice.

| Batch | Dataset | Requests | N tok/s | L tok/s | S tok/s | L/N | S/L | S/N | N AL | L AL | S AL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B4 | blazedit | 21 | 742.38 | 883.61 | 841.54 | +19.02% | -4.76% | +13.36% | 6.907 | 8.379 | 8.245 |
| B4 | speed_coding | 70 | 993.55 | 931.19 | 979.45 | -6.28% | +5.18% | -1.42% | 4.454 | 4.424 | 4.437 |
| B4 | speed_rag | 63 | 440.26 | 440.41 | 449.56 | +0.04% | +2.08% | +2.11% | 2.095 | 2.118 | 2.095 |
| B8 | blazedit | 21 | 889.68 | 1032.64 | 1045.71 | +16.07% | +1.27% | +17.54% | 6.724 | 8.317 | 8.246 |
| B8 | speed_coding | 70 | 1291.16 | 1317.29 | 1304.58 | +2.02% | -0.97% | +1.04% | 4.428 | 4.405 | 4.307 |
| B8 | speed_rag | 63 | 542.68 | 576.03 | 544.52 | +6.15% | -5.47% | +0.34% | 2.075 | 2.071 | 2.090 |
| B16 | blazedit | 21 | 867.26 | 928.31 | 927.39 | +7.04% | -0.10% | +6.93% | 6.895 | 7.862 | 7.833 |
| B16 | speed_coding | 70 | 1380.77 | 1398.46 | 1360.53 | +1.28% | -2.71% | -1.47% | 4.368 | 4.435 | 4.311 |
| B16 | speed_rag | 63 | 562.91 | 560.71 | 565.42 | -0.39% | +0.84% | +0.45% | 2.095 | 2.062 | 2.071 |

## Run identity

- Code: `18660ef660357f9c288221f4517c9e9e761e4299`
- Run ID: `full-noseed-qwen-18660`
- Device: `NVIDIA GeForce RTX 5070 Ti Laptop GPU`
- Script SHA-256: `79b75fceec2e97bbc902ec4df54729913a101656a63b909eb47d5e3dbb72b068`
- Dependency manifest SHA-256: `966d9f2114aa2e8aa29996b060ca3f6a6d6b700049968fe1c8279d14ee8f09ce`
- Total unique prompts: 154
