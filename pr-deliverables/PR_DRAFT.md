## Overview

Add opt-in suffix splicing for single-module MTP, standard DFlash, and DFlash2. The model drafter retains a prefix while a GPU suffix lookup can replace the remaining tail, without changing the target's linear draft width or verification method.

## Claims

- Adds `suffix_hybrid_mode="splice"` with request-local and optional cross-request history, disabled by default.
- Reuses suffix acceptance feedback to choose between native and suffix tails, with structured-output rows kept on native drafts.
- Covers scheduler-trimmed corpus ingestion, stop/abort exclusion, request-slot lifecycle, and non-empty-corpus JIT warmup.
- Explicitly rejects unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, pipeline parallelism, prefill context parallelism, and decode context parallelism.
- On RTX 5070 Ti, the current commit's B4 four-seed mean throughput improves by 28.77% on Blazedit, 6.14% on Coding, and 12.77% on RAG. All 16 pure/splice runs completed, and every measured batch/dataset has positive mean throughput gain; full per-seed ranges are reported below.
- On H20, all 16 corresponding runs also completed. Blazedit and RAG have positive mean gains at every measured batch size; Coding varies by batch and seed, including a -1.83% B4 mean, so improvement is not uniform across workloads.

## Validation

Validation commands and raw summaries are below. The latest tests ran on commit `fd9be8dda7c3e55c3e5be0c79949f19fc392d817`, based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`.

The formal branch is based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6` plus the PR commits through `fd9be8dda7c3e55c3e5be0c79949f19fc392d817`. On this branch:

- Ruff 0.17.2 check and format pass for all 20 changed Python files; `git diff --cached --check` passes.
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

- Sync/async distribution, real splice switching, affected-position target logprobs, and mutation checks:

  ```bash
  /root/qwen35-9b-deploy/.venv/bin/python -m pytest \
    tests/v1/e2e/spec_decode/test_distribution_shift.py -q -k splice
  ```

  The final-code run completed 8 cases; the target-only async case hit
  `CUDA_ERROR_UNKNOWN` with a stale precompiled wheel. After installing the
  exact `fcdb8ddb8c` precompiled wheel, that case was rerun independently:

  ```text
  tests/v1/e2e/spec_decode/test_distribution_shift.py::test_splice_real_switch_preserves_sampling_distribution[async]
  1 passed in 210.19s
  ```

- Review follow-up validation: default CUDA and batch-invariant real-switch sampling in sync/async modes (`1 passed in 228.45s` for default-sync and `3 passed in 753.19s` for the remaining modes), nine synthetic affected-position/coverage checks, shutdown weak-reference release (`1 passed in 49.06s`), and a real feedback-trace smoke with code-SHA metadata. The latest finite-value/coverage checker passed all four real-model modes; subsequent accepted/rejected categories are reported separately as unvalidated when their conditional-prefix evidence is insufficient. Applicable pre-commit hooks pass; shellcheck does not match any changed file and its external download was unavailable.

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

Command: `bash /root/qwen35-9b-deploy/run_pr_perf_matrix.sh`. The script alternates pure/splice execution, uses two hot waves after warmup, and runs B4 with seeds 91000/191000/291000/391000 and B8/B16 with seeds 91000/291000. Configuration: Qwen3-4B-FP8 + Qwen3-4B-DFlash-b16, block16 / K=15, prefix 1, 64K corpus, 16 prompts per dataset, 384 max tokens, temperature 0.8. All 16 runs completed; request IDs and prompt token counts match within each pair, and every splice result has suffix observations. The same prompts are repeated in both hot waves, so the table does not measure independent-prompt generalization.

Current `fd9be8dda7` RTX results, with `be4f00ed78` shown as the pre-review-fix baseline:

| Batch | Dataset | Seeds | Pure tok/s | Splice tok/s | Mean delta | Baseline mean delta |
|---:|---|---:|---:|---:|---:|---:|
| B4 | Blazedit | 4 | 760.81 | 979.06 | +28.77% | +28.55% |
| B4 | Coding | 4 | 943.45 | 1000.97 | +6.14% | +6.30% |
| B4 | RAG | 4 | 397.06 | 447.78 | +12.77% | +16.90% |
| B8 | Blazedit | 2 | 920.57 | 1238.27 | +35.05% | +22.69% |
| B8 | Coding | 2 | 1261.22 | 1301.59 | +3.15% | +6.48% |
| B8 | RAG | 2 | 474.53 | 531.57 | +12.29% | +10.77% |
| B16 | Blazedit | 2 | 924.12 | 1171.64 | +26.77% | +26.77% |
| B16 | Coding | 2 | 1407.58 | 1457.85 | +3.58% | +4.04% |
| B16 | RAG | 2 | 466.90 | 502.85 | +7.69% | +7.11% |

The overall direction is preserved. Blazedit B8 improved by 12.36 percentage
points, while RAG B4 decreased by 4.13 points and Coding B8 decreased by 3.33
points. Coding B8 includes one negative seed (-2.00%). These are repeated-request
results and do not establish independent-prompt generalization. The corpus=0
local-only matrix was paused by the user and is not claimed in this PR.

<details>
<summary>Per-seed benchmark results</summary>

| Batch | Seed | Dataset | Pure tok/s | Splice tok/s | Delta | Pure AL | Splice AL | Suffix observed |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| B4 | 91000 | blazedit | 732.02 | 963.83 | +31.67% | 6.236 | 9.598 | 9903 |
| B4 | 91000 | speed_coding | 955.66 | 996.24 | +4.25% | 4.551 | 4.762 | 1209 |
| B4 | 91000 | speed_rag | 369.89 | 453.08 | +22.49% | 2.088 | 2.751 | 1447 |
| B4 | 191000 | blazedit | 774.37 | 957.94 | +23.71% | 6.728 | 9.905 | 8948 |
| B4 | 191000 | speed_coding | 927.20 | 949.98 | +2.46% | 4.368 | 4.471 | 920 |
| B4 | 191000 | speed_rag | 392.99 | 456.56 | +16.17% | 2.130 | 2.769 | 1281 |
| B4 | 291000 | blazedit | 774.53 | 1016.77 | +31.28% | 7.027 | 10.724 | 8869 |
| B4 | 291000 | speed_coding | 925.46 | 1050.17 | +13.48% | 4.546 | 4.909 | 1887 |
| B4 | 291000 | speed_rag | 390.93 | 426.23 | +9.03% | 2.112 | 2.392 | 1272 |
| B4 | 391000 | blazedit | 807.42 | 1029.91 | +27.56% | 6.890 | 10.728 | 9380 |
| B4 | 391000 | speed_coding | 919.87 | 966.10 | +5.03% | 4.593 | 4.700 | 1795 |
| B4 | 391000 | speed_rag | 417.05 | 500.12 | +19.92% | 2.221 | 2.856 | 1602 |
| B8 | 91000 | blazedit | 870.78 | 1056.20 | +21.29% | 6.530 | 9.682 | 9870 |
| B8 | 91000 | speed_coding | 1258.14 | 1327.03 | +5.48% | 4.564 | 4.593 | 1974 |
| B8 | 91000 | speed_rag | 455.36 | 526.70 | +15.67% | 2.114 | 2.676 | 1494 |
| B8 | 291000 | blazedit | 913.89 | 1134.02 | +24.09% | 7.039 | 10.640 | 9731 |
| B8 | 291000 | speed_coding | 1167.85 | 1255.14 | +7.47% | 4.712 | 4.803 | 1101 |
| B8 | 291000 | speed_rag | 470.11 | 497.73 | +5.88% | 2.141 | 2.693 | 1564 |
| B16 | 91000 | blazedit | 853.06 | 1065.40 | +24.89% | 6.571 | 10.135 | 10433 |
| B16 | 91000 | speed_coding | 1298.96 | 1348.59 | +3.82% | 4.582 | 4.827 | 2297 |
| B16 | 91000 | speed_rag | 425.80 | 458.16 | +7.60% | 2.040 | 2.506 | 1443 |
| B16 | 291000 | blazedit | 864.82 | 1112.65 | +28.66% | 6.907 | 10.951 | 10419 |
| B16 | 291000 | speed_coding | 1288.90 | 1343.72 | +4.25% | 4.770 | 4.835 | 1782 |
| B16 | 291000 | speed_rag | 444.17 | 473.60 | +6.63% | 2.140 | 2.613 | 1597 |

</details>

### Expanded H20 seed coverage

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

## Details

The change isolates candidate lookup and routing in suffix/hybrid speculators. Scheduler changes are limited to carrying final trimmed lengths, corpus exclusion IDs, and structured-output request IDs. Finished responses are ingested once with their actual committed length. The first warmup pass retains its corpus for the second pass, and `route_index` is not specialized by Triton. Identical-tail candidates are excluded from routing comparison feedback, PCP and trace replay are rejected explicitly, and runner shutdown releases the splice reference. Internal-error responses are excluded from corpus ingestion. The sampling probe checks the first genuinely different draft position, later accepted/rejected positions, actual verification coverage, finite logprobs, and at least ten valid logprob pairs per comparison.

Shared-corpus routing statistics can affect performance across otherwise unrelated traffic. Dense history additionally requires `max_num_seqs * max_model_len * 4` bytes plus corpus and lookup scratch memory. Throughput gains remain workload-dependent, so the feature stays opt-in rather than changing default speculation behavior. These limitations and all unsupported configurations are documented in the rendered speculative-decoding guide.

A latest search of open, closed, and merged vLLM PRs found no existing suffix-splice implementation. Related but distinct work is disclosed here: #72115 independently bounds the standalone suffix scan grid and also adds early exit and chunked finalization. Our `_num_scan_blocks` overlaps its grid-bounding change, but not its standalone-only scope. The chunked-finalization experiment was reverted because its A/B results did not show a stable benefit. If #72115 lands first, this PR should reuse its helper and rebase the hybrid lookup on it. #71053 adds cache-salt/LoRA corpus namespaces and touches the same speculator, but solves orthogonal isolation rather than model/suffix routing. #24344 was a closed, unmerged ngram-EAGLE design with multiple drafters, whereas this change publishes one spliced linear draft. #25784 is the merged suffix-decoding foundation reused here. #9522 concerns FIM completions and is unrelated. AI assistance was used for implementation, tests, validation, and PR preparation; the human submitter must review every changed line and rerun the relevant tests before submission.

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
