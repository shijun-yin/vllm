# vllm serve / vllm bench serve — Qwen Blazedit

Source: `f65fa2f61d12c37ae0f2047c5d54fe327361ba74`, Python 3.14.4, RTX 5070 Ti. Each mode uses an independent `vllm serve` process with `VLLM_GPU_SYNC_CHECK=error`. N is native DFlash, L is request-local splice, and S is request-local plus shared-corpus splice.

Workload: 21 unique Blazedit prompts, original order, no seed or shuffle, raw completion prompts with the chat template skipped, maximum concurrency 4, up to 384 output tokens per request, prefix caching enabled, and the default max_num_batched_tokens. Dataset SHA-256: `de08c47a27cd6df842f7af6d2393fd6acf9f7632a71febaa00049a9806b4f9de`. The runner is `../h20_validation/run_serve_bench.sh`; raw server/client logs and detailed JSON are in this directory.

| Mode | Completed | Failed | Output tokens | Duration (s) | Output tok/s | Request/s | Mean TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| N | 21 | 0 | 8064 | 13.979 | 576.87 | 1.502 | 537.05 |
| L | 21 | 0 | 8064 | 18.785 | 429.28 | 1.118 | 541.21 |
| S | 21 | 0 | 8064 | 16.366 | 492.74 | 1.283 | 461.15 |

- L/N output throughput: -25.59%
- S/L output throughput: +14.78%
- S/N output throughput: -14.58%
- Outputs are unseeded and may differ; this is a serving performance comparison, not an exact-output check.
- This is one workload and one run per mode, not a multi-seed variability estimate or a cross-model generalization claim.
