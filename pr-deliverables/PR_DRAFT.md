### Motivation

Native DFlash drafting does not reuse repeated suffixes from the current request or completed requests. This change adds an opt-in GPU suffix lookup for repeated code-editing and RAG workloads while preserving the target's linear draft width and verification method. It is disabled by default and does not claim independent-prompt generalization.

### Modifications

- Adds `suffix_hybrid_mode="splice"` with request-local and optional cross-request history, disabled by default.
- Reuses suffix acceptance feedback to choose between native and suffix tails, with structured-output rows kept on native drafts.
- Covers scheduler-trimmed corpus ingestion, stop/abort exclusion, request-slot lifecycle, and non-empty-corpus JIT warmup.
- Explicitly rejects unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, pipeline parallelism, prefill context parallelism, and decode context parallelism.

### Result

Evidence archive: [raw results, logs, patch, and manifests](https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-results/pr-deliverables).

- On RTX 5070 Ti with Python 3.14.4, the current commit's B4 four-seed mean full-splice throughput improves by 28.79% on Blazedit, 3.29% on Coding, and 8.31% on RAG. All 24 adjacent N/L/S runs completed with matching manifests, and every measured batch/dataset has positive mean hot-throughput gain; full per-seed results are reported below.
- Historical H20 runs completed all 16 corresponding configurations on an earlier implementation. Blazedit and RAG have positive mean gains at every measured batch size; Coding varies by batch and seed, including a -1.83% B4 mean, so improvement is not uniform across workloads. These files predate code-SHA provenance and are not validation of the current commit.

### Validation

Validation commands and raw summaries are below. The latest tests ran on commit `ca1ea7370b0dc8f0c6f8a24a0a59688653bbd9fa`, based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`.

The formal branch is based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6` plus the PR commits through `ca1ea7370b0dc8f0c6f8a24a0a59688653bbd9fa`. On this branch:

Random K15 now passes all four default/batch-invariant and sync/async configurations. Each configuration has genuine random distribution groups and `unvalidated_categories=[]`; the final runs have 17 default-sync, 40 default-async, and 46/46 batch-invariant `rejected_after` target pairs. Native-only controls established that default-mode distribution and logprob differences also occur without splice, so cross-engine numerical-equivalence assertions are scoped to batch-invariant execution. Default runs still enforce affected-position integrity, finite logprobs, pairing coverage, genuine randomness, and rejected-after coverage.

- Ruff 0.17.2 check and format pass for all 22 changed Python files; `git diff --cached --check` passes.
- Ruff, markdownlint, typos, Buildkite key/tethering checks, config validation, dead-code checks, and all other applicable non-type hooks pass. The latest `uv check` reports the same 251 diagnostics on clean main and on this PR, so it introduces zero new type diagnostics. Dependency-compilation and shellcheck hooks do not match any changed file; their repositories were omitted from the temporary local runner configuration to avoid unrelated environment downloads.
- `CUDA_VISIBLE_DEVICES="" /root/qwen35-9b-deploy/.venv/bin/python -m pytest tests/test_config.py -q -k suffix`:

  ```text
  29 passed, 785 deselected, 17 warnings in 12.26s
  ```

- `/root/qwen35-9b-deploy/.venv/bin/python -m pytest tests/v1/spec_decode/test_hybrid_speculator.py tests/v1/spec_decode/test_suffix_speculator.py -q`:

  ```text
  48 passed in 19.10s
  ```

- Scheduler regression:

  ```bash
  CUDA_VISIBLE_DEVICES="" /root/qwen35-9b-deploy/.venv/bin/python -m pytest \
    tests/v1/core/test_scheduler.py -q \
    --deselect tests/v1/core/test_scheduler.py::test_async_scheduling_pp_allows_rescheduling_with_output_placeholders \
    --deselect tests/v1/core/test_scheduler.py::test_max_loras_counts_running_request_awaiting_output \
    --deselect tests/v1/core/test_scheduler.py::test_diffusion_read_deferral_keeps_a_longer_pp_wait
  ```

  ```text
  374 passed, 3 deselected in 149.51s (0:02:29)
  ```

  The three deselected cases require a multi-GPU PP world.

- Structured-output and real-switch distribution checks completed in sync/async modes on `fd9be8dda7`; the target-only async case was rerun independently after installing the exact `fcdb8ddb8c` precompiled wheel (`1 passed in 210.19s`). The later test-only commits do not change product code.

- Final-commit synthetic affected-position and mutation checks:

  ```bash
  HF_HUB_OFFLINE=1 /root/qwen35-9b-deploy/.venv/bin/python -m pytest -q \
    tests/v1/e2e/spec_decode/test_distribution_shift.py -k splice_affected
  ```

  ```text
  24 passed, 19 deselected in 11.44s
  ```

- Current real-switch sampling: K3 and fixed-prompt K15 each pass all four default/batch-invariant and sync/async configurations with the current strict checker. Fixed K15 uses 500 default, 1000 invariant-async, and 2000 invariant-sync samples and has `unvalidated_categories=[]`; its maximum absolute logprob error is at most `2.3841846541472478e-07`. The fixed prompt checks deterministic consistency rather than claiming stochastic coverage at every position. K3 invariant runs have only one visible `rejected_after` sample and mark that category insufficient; the dedicated random K15 test covers this path instead. Terminal stop/length trimming and fully trimmed async rounds are bounded by visible accepted prefixes, configured output limits, and draft width. Shutdown weak-reference release passed previously (`1 passed in 49.06s`). Applicable pre-commit hooks, including `ty`, pass; shellcheck does not match any changed file and its external download was unavailable.

- Random K15 uses 1000 samples per engine with fixed passage repetition followed by independent city/food choices. All four configurations pass with genuine random distribution groups and `unvalidated_categories=[]`. Default sync/async have 17/17 and 40/40 target-paired `rejected_after` positions; batch-invariant sync/async each have 46/46 with zero maximum absolute logprob error. The default-mode numerical assertions are not used because native-only controls reproduce both effects without splice: changing `max_num_seqs` from 256 to 128 gives `p=7.440168876962717e-06`, and native/target maximum logprob drift exactly equals splice/target drift at the affected positions. Default runs retain all structural, finite-logprob, coverage, randomness, and rejected-after checks. See `VALIDATION_STATUS.md` and the p20-p25 raw logs, including the native controls.

- Reproducibility: `PATCH_MANIFEST.json` records the baseline/target SHA and patch SHA-256. Applying `suffix-splice-upstream-fcdb8ddb8.patch` to a clean `fcdb8ddb8c` worktree passes `git apply --index --check`, produces exactly the target Git tree, and passes the same 24 synthetic tests plus collection of all 12 K3, fixed-prompt K15, and random K15 real-switch cases. Benchmark JSON now uses validated atomic publication. Scripts default to rerunning and only reuse complete matching manifests when `RESUME=1`; `run_nls_matrix.sh` defines adjacent, order-rotated N/L/S units. Result validation now also checks actual speculative configuration, per-request counts, spec metrics, acceptance-length recomputation, expected code/run IDs, and N/L identity. All 24 archived Python 3.14.4 results pass the stricter validator and regenerate a byte-identical performance report; N/L swap and wrong-code mutation checks fail as expected.

- MTP, standard DFlash, DFlash2 at concurrency 1 and 2, and string-stop corpus exclusion:

  ```bash
  /root/qwen35-9b-deploy/.venv/bin/python -m pytest \
    tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py -q -k splice
  ```

  ```text
  5 passed, 6 deselected, 95 warnings in 1025.69s (0:17:05)
  ```

- Latest-main cold-cache real-model smoke with `TRITON_CACHE_DIR=/root/.cache/triton-fcdb-revert-cold`: `HYBRID_SMOKE_OK`; no first-request `_suffix_finalize_kernel` or `_hybrid_route_publish_kernel` JIT. Raw log: `/root/qwen35-9b-deploy/pr-work/hybrid-smoke-revert.log`.

The PP/DCP/PCP regression cases failed with `DID NOT RAISE ValueError` before the configuration guard and passed after it (`3 passed, 17 warnings in 3.93s`).

### Performance

Command: `PY=/root/qwen35-9b-deploy/.venv-py314/bin/python bash /root/qwen35-9b-deploy/run_nls_matrix.sh`. Measurements use Python 3.14.4, torch 2.14.0+cu132, transformers 5.27.1, and Triton 3.8.0; every JSON records the complete dependency manifest and hash. The initial Python 3.12 run is retained only as an engineering sensitivity reference. Each batch/seed unit runs N (native DFlash), L (request-local splice), and S (full splice) adjacently with order rotation, two hot waves after warmup, and identical manifests. B4 uses seeds 91000/191000/291000/391000 and B8/B16 use 91000/291000. Configuration: Qwen3-4B-FP8 + Qwen3-4B-DFlash-b16, block16 / K=15, prefix 1, 16 prompts per dataset, 384 max tokens, temperature 0.8. All 24 runs completed on `7702b96c4f`; code, script, model configuration, dataset, request, device, and run-ID manifests match within every unit. The same prompts are repeated in both hot waves, so these results do not measure independent-prompt generalization.

Current same-round hot-throughput results; the final column is the earlier cross-run fd9 S/N reference:

| Batch | Dataset | Seeds | L/N | S/L | S/N | fd9 S/N reference |
|---:|---|---:|---:|---:|---:|---:|
| B4 | Blazedit | 4 | +13.06% | +13.93% | +28.79% | +28.77% |
| B4 | Coding | 4 | -0.98% | +4.32% | +3.29% | +6.14% |
| B4 | RAG | 4 | -0.70% | +9.08% | +8.31% | +12.77% |
| B8 | Blazedit | 2 | +8.78% | +14.68% | +24.75% | +35.05% |
| B8 | Coding | 2 | -3.52% | +5.99% | +2.19% | +3.15% |
| B8 | RAG | 2 | -0.32% | +7.67% | +7.32% | +12.29% |
| B16 | Blazedit | 2 | +11.13% | +13.56% | +26.17% | +26.77% |
| B16 | Coding | 2 | -0.35% | +1.90% | +1.54% | +3.58% |
| B16 | RAG | 2 | -1.13% | +8.46% | +7.17% | +7.69% |

All nine S/N mean cells are positive. S/L is positive in all 24 per-seed pairs,
which directly supports an incremental corpus benefit on repeated requests. Cold
S/L is negative in 12/24 pairs, so this benefit must not be generalized to fresh
independent traffic. Request-local matching is consistently beneficial for
Blazedit, but not for Coding or RAG. See `pr-performance-nls-py314/PERFORMANCE.md`
for cold and hot aggregates. The older
fd9 and local-only matrices remain historical sensitivity references, not the
current same-round evidence.

The independent-prompt G0/G3 experiment completed two seeds with eight disjoint
same-domain history prompts and eight measurement prompts. G3/G0 is negative in
5/6 dataset-seed pairs; only seed 91000 RAG is positive (+4.02%), while seed
291000 RAG is -2.53%. This does not establish repeatable independent-prompt
generalization. See `CROSS_REQUEST_ABLATION.md` for acceptance lengths, output
volumes, and timing.

<details>
<summary>Per-seed same-round hot results</summary>

| Batch | Seed | Dataset | N tok/s | L tok/s | S tok/s | L/N | S/L | S/N | N AL | L AL | S AL |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B4 | 91000 | blazedit | 799.98 | 917.54 | 1075.42 | +14.69% | +17.21% | +34.43% | 6.247 | 8.114 | 10.305 |
| B4 | 91000 | speed_coding | 1039.76 | 1056.61 | 1066.56 | +1.62% | +0.94% | +2.58% | 4.677 | 4.691 | 4.711 |
| B4 | 91000 | speed_rag | 428.41 | 421.40 | 471.95 | -1.64% | +11.99% | +10.16% | 2.129 | 2.075 | 2.511 |
| B4 | 191000 | blazedit | 822.45 | 932.88 | 1053.32 | +13.43% | +12.91% | +28.07% | 6.630 | 8.345 | 9.875 |
| B4 | 191000 | speed_coding | 1028.43 | 1039.17 | 1073.56 | +1.04% | +3.31% | +4.39% | 4.406 | 4.489 | 4.713 |
| B4 | 191000 | speed_rag | 431.43 | 432.87 | 467.15 | +0.33% | +7.92% | +8.28% | 2.122 | 2.155 | 2.597 |
| B4 | 291000 | blazedit | 840.08 | 967.87 | 1072.10 | +15.21% | +10.77% | +27.62% | 7.084 | 8.577 | 10.589 |
| B4 | 291000 | speed_coding | 1107.87 | 1026.61 | 1065.11 | -7.34% | +3.75% | -3.86% | 4.685 | 4.545 | 4.658 |
| B4 | 291000 | speed_rag | 431.40 | 426.30 | 464.27 | -1.18% | +8.91% | +7.62% | 2.156 | 2.117 | 2.462 |
| B4 | 391000 | blazedit | 840.85 | 915.67 | 1051.38 | +8.90% | +14.82% | +25.04% | 6.900 | 8.267 | 10.539 |
| B4 | 391000 | speed_coding | 1005.53 | 1012.89 | 1106.83 | +0.73% | +9.27% | +10.07% | 4.562 | 4.577 | 5.011 |
| B4 | 391000 | speed_rag | 436.81 | 435.39 | 468.11 | -0.32% | +7.51% | +7.16% | 2.200 | 2.156 | 2.635 |
| B8 | 91000 | blazedit | 943.00 | 1016.08 | 1167.90 | +7.75% | +14.94% | +23.85% | 6.536 | 8.035 | 9.784 |
| B8 | 91000 | speed_coding | 1390.52 | 1288.36 | 1389.82 | -7.35% | +7.88% | -0.05% | 4.688 | 4.579 | 4.752 |
| B8 | 91000 | speed_rag | 492.69 | 486.80 | 529.26 | -1.20% | +8.72% | +7.42% | 2.060 | 2.037 | 2.515 |
| B8 | 291000 | blazedit | 971.34 | 1066.59 | 1220.44 | +9.81% | +14.42% | +25.65% | 7.030 | 8.828 | 10.575 |
| B8 | 291000 | speed_coding | 1340.11 | 1344.36 | 1399.60 | +0.32% | +4.11% | +4.44% | 4.740 | 4.665 | 4.991 |
| B8 | 291000 | speed_rag | 494.40 | 497.15 | 530.06 | +0.56% | +6.62% | +7.21% | 2.115 | 2.107 | 2.571 |
| B16 | 91000 | blazedit | 925.28 | 1006.36 | 1153.47 | +8.76% | +14.62% | +24.66% | 6.581 | 7.846 | 10.038 |
| B16 | 91000 | speed_coding | 1431.52 | 1422.19 | 1447.46 | -0.65% | +1.78% | +1.11% | 4.572 | 4.578 | 4.934 |
| B16 | 91000 | speed_rag | 458.26 | 458.34 | 473.11 | +0.02% | +3.22% | +3.24% | 2.044 | 2.028 | 2.374 |
| B16 | 291000 | blazedit | 935.97 | 1062.28 | 1195.06 | +13.49% | +12.50% | +27.68% | 6.907 | 8.771 | 10.958 |
| B16 | 291000 | speed_coding | 1410.33 | 1409.67 | 1438.12 | -0.05% | +2.02% | +1.97% | 4.768 | 4.801 | 4.793 |
| B16 | 291000 | speed_rag | 473.32 | 462.52 | 525.90 | -2.28% | +13.70% | +11.11% | 2.140 | 2.099 | 2.669 |

</details>

### Expanded H20 seed coverage

These are historical results from an earlier implementation, not measurements of `ca1ea7370b`. The raw H20 JSON predates code-SHA/dirty-tree provenance and still contains the retired `corpus_key_mode` field. Do not combine its win rates with the current RTX matrix or treat it as final-code performance evidence.

The matrix was expanded with six additional independent seed bases. Including
the original runs, B4 has 10 seeds and B8/B16 have 8 seeds per dataset. The
original seed bases are 91000/191000/291000/391000; the added bases are
491000/591000/691000/791000/891000/991000. B8/B16 use 91000/291000 plus the six
added bases. Paired deltas are summarized below; repeated runs of the same seed
are not counted as independent samples. Every measurement repeats the same 16
prompts and combines two hot waves, so these results measure repeated-request
performance rather than independent-prompt generalization.

| Batch | Dataset | Seeds | Mean delta | Median delta | Delta range | Negative seeds |
|---|---|---:|---:|---:|---:|---:|
| B4 | Blazedit | 10 | +12.92% | +12.79% | +7.20% .. +20.00% | 0/10 |
| B4 | Coding | 10 | +2.48% | +4.19% | -4.73% .. +7.94% | 3/10 |
| B4 | RAG | 10 | +12.34% | +12.28% | +6.37% .. +19.09% | 0/10 |
| B8 | Blazedit | 8 | +18.14% | +18.70% | +6.68% .. +29.41% | 0/8 |
| B8 | Coding | 8 | +0.16% | -0.48% | -6.66% .. +9.19% | 5/8 |
| B8 | RAG | 8 | +12.28% | +13.32% | +7.70% .. +16.67% | 0/8 |
| B16 | Blazedit | 8 | +14.61% | +12.09% | +4.97% .. +29.93% | 0/8 |
| B16 | Coding | 8 | +4.17% | +4.80% | -9.08% .. +18.23% | 3/8 |
| B16 | RAG | 8 | +10.69% | +9.32% | +3.95% .. +24.55% | 0/8 |

All 26 Blazedit and all 26 RAG pairs are positive. Coding is not consistently
beneficial: 11/26 pairs are negative, and B8 has a +0.16% mean and -0.48%
median. These expanded results reinforce the workload-dependent claim rather
than supporting universal improvement.

### H20

The same 16-run matrix also completed on an NVIDIA H20 (96 GB, driver
580.126.09), using the same models, seeds, request ordering, and block16 / K=15
DFlash configuration. Request IDs and prompt token counts match within every pair, and
all splice results have suffix observations.

| Batch | Dataset | Seeds | Pure tok/s | Splice tok/s | Mean delta | Delta range |
|---:|---|---:|---:|---:|---:|---:|
| B4 | Blazedit | 4 | 1748.39 | 2004.01 | +14.65% | +12.58% .. +20.00% |
| B4 | Coding | 4 | 1792.55 | 1759.83 | -1.83% | -4.73% .. +4.07% |
| B4 | RAG | 4 | 812.04 | 890.08 | +9.64% | +6.37% .. +13.57% |
| B8 | Blazedit | 2 | 2373.30 | 2949.65 | +24.33% | +21.07% .. +27.58% |
| B8 | Coding | 2 | 2726.79 | 2761.11 | +1.90% | -5.39% .. +9.19% |
| B8 | RAG | 2 | 1049.63 | 1202.13 | +14.58% | +13.47% .. +15.68% |
| B16 | Blazedit | 2 | 2692.59 | 3309.53 | +23.00% | +16.07% .. +29.93% |
| B16 | Coding | 2 | 3081.86 | 3360.28 | +9.05% | +7.65% .. +10.45% |
| B16 | RAG | 2 | 995.65 | 1158.47 | +16.68% | +8.80% .. +24.55% |

Blazedit and RAG have positive mean gains at every measured batch size. Coding
is workload- and batch-dependent: the B4 mean is -1.83%, B8 is mixed across
seeds, and B16 has a +9.05% mean gain. H20 therefore does not support a claim of
uniform improvement across all workloads. Targeted reverse-order repeats of
four Coding pairs reproduced the same signs and acceptance lengths: B4/191000
changed from -4.08% to -4.51%, B4/291000 from -4.73% to -4.86%, B4/391000 from
+4.07% to +3.98%, and B8/291000 from -5.39% to -5.47%. The variation is
therefore reproducible seed dependence rather than run ordering or timing noise.
The batch-scaling trend is also hardware-dependent. RTX Coding/RAG mean gains
generally narrow as batch size increases, whereas H20 Coding gains move from
-1.83% (B4) to +1.90% (B8) to +9.05% (B16), and RAG gains move from +9.64% to
+14.58% to +16.68%. Neither hardware's scaling trend should be extrapolated to
the other. Stage profiling points to verification-round counts and inter-step
scheduling gaps, including batch drain, rather than suffix-kernel scaling. For
example, H20 B16 RAG reduced calls from 372 to 303 and inter-step gaps from
4700 ms to 3962 ms; RTX B16 RAG reduced calls from 320 to 291, but gaps only
moved from 9872 ms to 9780 ms. Conversely, H20 B4 Coding increased calls from
580 to 612 and gaps from 5796 ms to 6067 ms. These instrumented runs explain the
mechanism; their profiled throughput deltas are not used for the headline tables.

<details>
<summary>H20 per-seed benchmark results</summary>

| Batch | Seed | Dataset | Pure tok/s | Splice tok/s | Delta | Pure AL | Splice AL | Suffix observed |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| B4 | 91000 | blazedit | 1755.99 | 1984.87 | +13.03% | 6.543 | 8.220 | 3324 |
| B4 | 91000 | speed_coding | 1792.47 | 1746.34 | -2.57% | 4.702 | 4.797 | 1228 |
| B4 | 91000 | speed_rag | 808.66 | 918.36 | +13.57% | 2.107 | 2.577 | 1198 |
| B4 | 191000 | blazedit | 1758.99 | 1980.28 | +12.58% | 6.705 | 8.147 | 2995 |
| B4 | 191000 | speed_coding | 1739.35 | 1668.38 | -4.08% | 4.410 | 4.383 | 538 |
| B4 | 191000 | speed_rag | 834.34 | 901.02 | +7.99% | 2.169 | 2.640 | 1285 |
| B4 | 291000 | blazedit | 1762.76 | 1991.80 | +12.99% | 6.897 | 8.261 | 3061 |
| B4 | 291000 | speed_coding | 1839.11 | 1752.08 | -4.73% | 4.857 | 4.628 | 770 |
| B4 | 291000 | speed_rag | 814.78 | 866.65 | +6.37% | 2.160 | 2.638 | 1186 |
| B4 | 391000 | blazedit | 1715.83 | 2059.09 | +20.00% | 6.690 | 8.384 | 3309 |
| B4 | 391000 | speed_coding | 1799.27 | 1872.52 | +4.07% | 4.629 | 5.011 | 1631 |
| B4 | 391000 | speed_rag | 790.37 | 874.29 | +10.62% | 2.113 | 2.468 | 1284 |
| B8 | 91000 | blazedit | 2403.31 | 2909.63 | +21.07% | 6.856 | 10.049 | 9424 |
| B8 | 91000 | speed_coding | 2487.36 | 2715.93 | +9.19% | 4.597 | 4.661 | 970 |
| B8 | 91000 | speed_rag | 1094.82 | 1242.27 | +13.47% | 2.122 | 2.609 | 1362 |
| B8 | 291000 | blazedit | 2343.29 | 2989.66 | +27.58% | 6.681 | 10.244 | 9905 |
| B8 | 291000 | speed_coding | 2966.23 | 2806.29 | -5.39% | 4.940 | 4.792 | 1290 |
| B8 | 291000 | speed_rag | 1004.45 | 1161.99 | +15.68% | 2.056 | 2.443 | 1514 |
| B16 | 91000 | blazedit | 2727.56 | 3165.88 | +16.07% | 6.812 | 8.772 | 3371 |
| B16 | 91000 | speed_coding | 3040.73 | 3358.63 | +10.45% | 4.358 | 5.050 | 2004 |
| B16 | 91000 | speed_rag | 1036.53 | 1127.76 | +8.80% | 1.940 | 2.573 | 1341 |
| B16 | 291000 | blazedit | 2657.63 | 3453.17 | +29.93% | 6.574 | 10.321 | 10207 |
| B16 | 291000 | speed_coding | 3122.99 | 3361.92 | +7.65% | 4.604 | 4.629 | 1529 |
| B16 | 291000 | speed_rag | 954.78 | 1189.17 | +24.55% | 2.018 | 2.713 | 1462 |

</details>

H20 GPU-kernel validation also passed: `46 passed in 26.13s`. A cold-cache
real-model smoke completed with block16 / K=15 and 342 accepted positions and
347 observed positions in the suffix feedback counters. These counters can decay
and are not independent splice events.

### Details

The change isolates candidate lookup and routing in suffix/hybrid speculators. Scheduler changes are limited to carrying final trimmed lengths, corpus exclusion IDs, and structured-output request IDs. Finished responses are ingested once with their actual committed length. The first warmup pass retains its corpus for the second pass, and `route_index` is not specialized by Triton. Identical-tail candidates are excluded from routing comparison feedback, PCP and trace replay are rejected explicitly, and runner shutdown releases the splice reference. Internal-error responses are excluded from corpus ingestion. The sampling probe checks the first genuinely different draft position, later accepted/rejected positions, actual verification coverage, finite logprobs, and at least ten valid logprob pairs per comparison.

The shared corpus contains completed prompt and output tokens and is not a tenant or security boundary. Deployments with mutually untrusted users must disable splice or set `suffix_decoding_corpus_tokens=0`, or isolate them in separate engines; this change does not add cache-salt or LoRA namespaces. Corpus capacity and dense history memory are bounded by configuration, with dense history additionally requiring `max_num_seqs * max_model_len * 4` bytes plus corpus and lookup scratch memory. Shared-corpus routing statistics can affect performance across otherwise unrelated traffic. Throughput gains remain workload-dependent, so the feature stays opt-in rather than changing default speculation behavior. These limitations and all unsupported configurations are documented in the rendered speculative-decoding guide.

A fresh [2026-12-23 duplicate review](https://github.com/shijun-yin/vllm/blob/pr/suffix-splice-results/pr-deliverables/DUPLICATE_CHECK.md) of open, closed, and merged vLLM PRs (`suffix splice`, `splice suffix`, `DFlash suffix`, `hybrid suffix decoding`, and `cross-request speculative`) found no existing model/suffix splicing implementation. Direct overlaps are disclosed rather than treated as duplicates: #73616 moves suffix-corpus admission to frontend-approved, output-only token spans. It shares this PR's ingestion path but does not implement hybrid draft routing or splicing. If #73616 lands first, this PR must reuse its approved-token admission path and remove duplicate ingestion. #71053 adds cache-salt/LoRA corpus namespaces and remains an orthogonal isolation change that must be preserved on rebase. #72115 independently bounds the standalone suffix scan grid and adds early exit/chunked finalization; `_num_scan_blocks` overlaps only its grid-bounding scope, and the unstable chunked-finalization experiment was reverted here. #72422 batches DFlash context-KV writes, #76903 changes GDN verification-state stores, and #74201 adds a grammar drafter; none performs suffix splicing. #24344 was a closed, unmerged multi-drafter ngram-EAGLE design, whereas this change publishes one spliced linear draft. #25784 is the merged suffix-decoding foundation reused here, and #9522 concerns unrelated FIM completions. AI assistance was used for implementation, tests, validation, and PR preparation; the human submitter must review every changed line and rerun the relevant tests before submission.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill.
- [x] AI assistance was used during the creation of this PR.
- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Static, CPU, GPU, sync/async, multi-model, and multi-seed validation completed; hardware gaps are disclosed.
- [x] **Code Quality and Style:** Documentation and examples are included.
- [x] **Pull Request Contents:** Commands, raw summaries, benchmark ranges, tradeoffs, AI assistance, and duplicate-work checks are included.
</details>
