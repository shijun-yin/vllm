# Full-dataset no-seed Qwen N/L/S performance

Each of the 21 Blazedit, 70 Coding, and 63 RAG prompts is executed once in original dataset order. No request or engine seed is set, and no dataset shuffle, warmup wave, or repeated hot wave is used. Model loading is excluded; first-request runtime work is included. N is native DFlash, L is request-local splice, and S is full splice.

| Batch | Dataset | Requests | N tok/s | L tok/s | S tok/s | L/N | S/L | S/N | N AL | L AL | S AL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B4 | blazedit | 21 | 816.49 | 908.59 | 920.69 | +11.28% | +1.33% | +12.76% | 6.914 | 8.266 | 8.252 |
| B4 | speed_coding | 70 | 1050.07 | 1038.42 | 1035.79 | -1.11% | -0.25% | -1.36% | 4.464 | 4.436 | 4.354 |
| B4 | speed_rag | 63 | 465.46 | 460.05 | 465.52 | -1.16% | +1.19% | +0.01% | 2.151 | 2.120 | 2.111 |
| B8 | blazedit | 21 | 928.22 | 1020.24 | 1038.55 | +9.91% | +1.79% | +11.89% | 6.729 | 8.046 | 8.053 |
| B8 | speed_coding | 70 | 1414.06 | 1363.35 | 1367.93 | -3.59% | +0.34% | -3.26% | 4.501 | 4.433 | 4.333 |
| B8 | speed_rag | 63 | 574.41 | 564.02 | 584.71 | -1.81% | +3.67% | +1.79% | 2.068 | 2.071 | 2.063 |
| B16 | blazedit | 21 | 921.85 | 1005.55 | 1014.18 | +9.08% | +0.86% | +10.02% | 6.802 | 8.194 | 8.321 |
| B16 | speed_coding | 70 | 1464.19 | 1448.31 | 1469.21 | -1.08% | +1.44% | +0.34% | 4.368 | 4.381 | 4.418 |
| B16 | speed_rag | 63 | 599.65 | 608.59 | 597.26 | +1.49% | -1.86% | -0.40% | 2.095 | 2.101 | 2.071 |

## Validation-copy provenance

The validation copy differs only by CRLF-to-LF normalization of `tools/pre_commit/update-dockerfile-graph.sh` used by the lint environment. Model and test behavior are unchanged; the formal commit itself is clean.

## Run identity

- Code: `64de21cd03b0e996f52118e5bb459eb738b9e980`
- Run ID: `full-noseed-qwen-64de`
- Device: `NVIDIA GeForce RTX 5070 Ti Laptop GPU`
- Script SHA-256: `2dc20aaefda91f1b9b6dc05748eee9d7e65c8497d3204060c75757a9603ec82a`
- Dependency manifest SHA-256: `529e9defed78446b36a3b1755fce80028cdd387033eae2815920f3ddea600c9f`
- Total unique prompts: 154
