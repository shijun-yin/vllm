### Motivation

Native DFlash drafting does not reuse repeated suffixes from the current request or completed requests. This change adds an opt-in GPU suffix lookup for repeated code-editing and RAG workloads while preserving the target's linear draft width and verification method. It is disabled by default and does not claim independent-prompt generalization.

### Modifications

- Adds `suffix_hybrid_mode="splice"` with request-local and optional cross-request history, disabled by default.
- Reuses suffix acceptance feedback to choose between native and suffix tails, with structured-output rows kept on native drafts.
- Covers scheduler-trimmed corpus ingestion, stop/abort exclusion, request-slot lifecycle, and non-empty-corpus JIT warmup.
- Restricts shared candidates to response tokens from the same current document; prompt tokens are matching context only, and stale index entries are excluded before one-position-one-vote ranking.
- Explicitly rejects unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, pipeline parallelism, prefill context parallelism, and decode context parallelism.

### Result

Evidence archive: [raw results, logs, patch, and manifests](https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-results/pr-deliverables).

- On RTX 5070 Ti with Python 3.14.4 at `80c92491a3`, B4 four-seed mean full-splice throughput improves by 27.77% on Blazedit, 3.94% on Coding, and 7.81% on RAG. All 24 adjacent N/L/S runs completed with matching manifests, and every measured batch/dataset has positive mean hot-throughput gain; full per-seed results are reported below. The earlier `7702b96c4f` matrix remains an engineering reference.
- Historical H20 runs completed all 16 corresponding configurations on an earlier implementation. Blazedit and RAG have positive mean gains at every measured batch size; Coding varies by batch and seed, including a -1.83% B4 mean, so improvement is not uniform across workloads. These files predate code-SHA provenance and are not validation of the current commit. A final H20 run will use `18660ef660` with the fixed correctness, sampling, and N/L/S protocol in `H20_FINAL_VALIDATION_PLAN.md`. It covers the primary Qwen3-4B pair and a second independent pair, `meta-models/Muse-Glimmer-1.5-30B` plus `meta-models/Muse-Glimmer-1.5-30B-assistant` (K=16), with separate artifacts. Qwen completes first; Muse weights resume downloading in parallel, but Muse tests start only after Qwen is complete and the full weights are verified. The earlier Muse download was incomplete and produced no results. No current-H20 result is claimed before that run completes.

### Validation

Validation commands and raw summaries are below. The final test dispatch is `18660ef660357f9c288221f4517c9e9e761e4299`, based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`; the production implementation is unchanged from the kernel-tested `2dc0c9f775`.

The formal branch is based on upstream main `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6` plus the PR commits through `18660ef660357f9c288221f4517c9e9e761e4299`. On this branch:

All 13 sampling scenarios have parameter-matched staged evidence: K3, fixed/random K15, and shutdown; this was not a single invocation. The fixed-prompt coverage runs use 1000 default, 1000 invariant-async, and 4000 invariant-sync requests. Random K15 uses the default route interval 0 except for BI async, which uses explicit interval 1 because the default route had insufficient later-rejection coverage. These changes affect tests only. The 58 kernel tests pass on `2dc0c9f775`, whose production implementation is unchanged in the final commit. MTP, standard DFlash, DFlash2 single/double request, and string-stop E2E also pass. The N/L/S matrix remains reference evidence from `80c92491a3`.

- Ruff 0.17.2 check and format pass for all 22 changed Python files; `git diff --cached --check` passes.
- Ruff, markdownlint, typos, Buildkite key/tethering checks, config validation, dead-code checks, and all other applicable non-type hooks pass. The latest `uv check` reports the same 251 diagnostics on clean main and on this PR, so it introduces zero new type diagnostics. Dependency-compilation and shellcheck hooks do not match any changed file; their repositories were omitted from the temporary local runner configuration to avoid unrelated environment downloads.
- `CUDA_VISIBLE_DEVICES="" /root/qwen35-9b-deploy/.venv/bin/python -m pytest tests/test_config.py -q -k suffix`:

  ```text
  29 passed, 785 deselected, 17 warnings in 12.26s
  ```

- `/root/qwen35-9b-deploy/.venv/bin/python -m pytest tests/v1/spec_decode/test_hybrid_speculator.py tests/v1/spec_decode/test_suffix_speculator.py -q` on `2dc0c9f775`:

  ```text
  58 passed in 17.75s
  ```

  Raw output: `h20_results/p32-simplified-kernels.log`. The previous 57-test log remains at `h20_results/p31-current-hybrid-suffix.log`.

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
    tests/v1/e2e/spec_decode/test_distribution_shift.py \
    -k "splice_affected or random_switch_requires or default_native or default_reports"
  ```

  ```text
  27 passed, 19 deselected in 9.07s
  ```

- Shared-corpus candidate validation: the new prompt-drafting and stale-document tie tests fail on `ca1ea7370b` (`3 failed, 1 passed`). After the document-tag fix and simplification, all 40 suffix kernel tests and all 58 hybrid/suffix tests pass on `2dc0c9f775`. Candidate starts and continuations now require the same current response document, including matched-source ownership and index-document validation.

- Sampling test status: Default compares splice/native and native/native_repeat logprobs, while target-only checks are `structure_only`; unexecuted distribution checks are `distribution_unchecked`. Parameter-matched random K15 evidence is:

  | Case | Exploration interval | Rejected-after pairs, native / target | Raw record |
  |---|---:|---:|---|
  | Default sync | 0 | 33 / 33 | `h20_results/p33-current-sampling-e2e.log` |
  | Default async | 0 | 35 / 35 | `h20_results/p33-current-sampling-e2e.log` |
  | Batch Invariant sync | 0 | 42 / 42 | `h20_results/p33-current-sampling-e2e.log` |
  | Batch Invariant async | 1 | 85 / 85 | `h20_results/p35-random-invariant-async-explore.log` |

  All four reports have `unvalidated_categories=[]`; the strict random rejected-after intersection is empty and is not claimed as validated. The 27 sampling CPU checks and four DFlash2 comparator CPU checks also pass. `p34-sampling-coverage-completion.log` records the fixed-prompt coverage completion and the failed default-route BI async attempt.

- Reproducibility: `PATCH_MANIFEST.json` records the baseline/target SHA and patch SHA-256. Applying `suffix-splice-upstream-fcdb8ddb8.patch` to a clean `fcdb8ddb8c` worktree passes `git apply --index --check`, produces exactly the target Git tree, and is independently apply/tree verified; the current sampling CPU suite has 27 passing checks. Benchmark JSON now uses validated atomic publication. Scripts default to rerunning and only reuse complete matching manifests when `RESUME=1`; `run_nls_matrix.sh` defines adjacent, order-rotated N/L/S units. Result validation now also checks actual speculative configuration, per-request counts, spec metrics, acceptance-length recomputation, expected code/run IDs, and N/L identity. All 24 reference Python 3.14.4 results at `80c92491a3` pass the strict validator and regenerate `pr-performance-nls-80c/PERFORMANCE.md` byte-identically, including unrounded pair outcomes. Original measurement tables are unchanged. G0/G3, optional-warmup, zero-draft, and invalid-argument CPU checks pass; N/L swap, disabled warmup, and wrong-code inputs fail under the strict protocol.

- Splice E2E: MTP, standard DFlash, DFlash2 at concurrency 1 and 2, and string-stop corpus exclusion pass on the current implementation. The DFlash2 batch case compares splice directly with native and uses native/native_repeat as the baseline; target retains the original approximate comparison. The `0.1` bound was not widened.

- Latest-main cold-cache real-model smoke with `TRITON_CACHE_DIR=/root/.cache/triton-fcdb-revert-cold`: `HYBRID_SMOKE_OK`; no first-request `_suffix_finalize_kernel` or `_hybrid_route_publish_kernel` JIT. Raw log: `/root/qwen35-9b-deploy/pr-work/hybrid-smoke-revert.log`.

The PP/DCP/PCP regression cases failed with `DID NOT RAISE ValueError` before the configuration guard and passed after it (`3 passed, 17 warnings in 3.93s`).

### Performance

Command: `PY=/root/qwen35-9b-deploy/.venv-py314/bin/python bash /root/qwen35-9b-deploy/run_nls_matrix.sh`. Measurements use Python 3.14.4, torch 2.14.0+cu132, transformers 5.27.1, and Triton 3.8.0; every JSON records the complete dependency manifest and hash. The initial Python 3.12 run is retained only as an engineering sensitivity reference. Each batch/seed unit runs N (native DFlash), L (request-local splice), and S (full splice) adjacently with order rotation, two hot waves after warmup, and identical manifests. B4 uses seeds 91000/191000/291000/391000 and B8/B16 use 91000/291000. Configuration: Qwen3-4B-FP8 + Qwen3-4B-DFlash-b16, block16 / K=15, prefix 1, 16 prompts per dataset, 384 max tokens, temperature 0.8. All 24 runs completed on `80c92491a3cfc121f45af43e19f69969248a1fa2`; code, script, model configuration, dataset, request, device, and run-ID manifests match within every unit. The same prompts are repeated in both hot waves, so these results do not measure independent-prompt generalization.

Current same-round hot-throughput results; the final column is the previous `7702b96c4f` S/N reference:

| Batch | Dataset | Seeds | L/N | S/L | S/N | 7702 S/N reference |
|---:|---|---:|---:|---:|---:|---:|
| B4 | Blazedit | 4 | +11.06% | +15.10% | +27.77% | +28.79% |
| B4 | Coding | 4 | -0.87% | +4.91% | +3.94% | +3.29% |
| B4 | RAG | 4 | -1.68% | +9.64% | +7.81% | +8.31% |
| B8 | Blazedit | 2 | +9.34% | +14.76% | +25.47% | +24.75% |
| B8 | Coding | 2 | -3.71% | +5.19% | +1.22% | +2.19% |
| B8 | RAG | 2 | -0.61% | +8.76% | +8.08% | +7.32% |
| B16 | Blazedit | 2 | +12.04% | +12.88% | +26.44% | +26.17% |
| B16 | Coding | 2 | +2.35% | +0.69% | +3.02% | +1.54% |
| B16 | RAG | 2 | -0.53% | +8.13% | +7.52% | +7.17% |

All nine S/N mean cells are positive. S/L is positive in 22/24 per-seed pairs,
with both regressions on Coding, and S/N is positive in 23/24 pairs. These
unrounded pair outcomes support an incremental corpus benefit on repeated requests
without hiding individual regressions. Cold S/L is negative in 11/24 pairs, so this
benefit must not be generalized to fresh independent traffic. Request-local matching is consistently beneficial for
Blazedit, but not for Coding or RAG. See `pr-performance-nls-80c/PERFORMANCE.md`
for cold and hot aggregates. The `7702b96c4f` and local-only matrices remain
historical sensitivity references, not the current same-round evidence.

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
| B4 | 91000 | blazedit | 803.80 | 917.03 | 1031.90 | +14.09% | +12.53% | +28.38% | 6.247 | 8.114 | 10.305 |
| B4 | 91000 | speed_coding | 1002.79 | 1058.19 | 1051.38 | +5.53% | -0.64% | +4.85% | 4.677 | 4.691 | 4.664 |
| B4 | 91000 | speed_rag | 427.62 | 424.95 | 471.35 | -0.62% | +10.92% | +10.23% | 2.129 | 2.075 | 2.511 |
| B4 | 191000 | blazedit | 825.55 | 924.25 | 1073.11 | +11.96% | +16.11% | +29.99% | 6.630 | 8.345 | 9.875 |
| B4 | 191000 | speed_coding | 1000.13 | 994.33 | 1075.72 | -0.58% | +8.19% | +7.56% | 4.406 | 4.489 | 4.713 |
| B4 | 191000 | speed_rag | 431.69 | 427.06 | 465.26 | -1.07% | +8.94% | +7.78% | 2.122 | 2.155 | 2.597 |
| B4 | 291000 | blazedit | 847.33 | 936.34 | 1041.34 | +10.50% | +11.21% | +22.90% | 7.084 | 8.577 | 10.589 |
| B4 | 291000 | speed_coding | 1090.65 | 1022.39 | 1034.29 | -6.26% | +1.16% | -5.17% | 4.685 | 4.537 | 4.658 |
| B4 | 291000 | speed_rag | 431.57 | 419.47 | 461.57 | -2.80% | +10.04% | +6.95% | 2.156 | 2.117 | 2.462 |
| B4 | 391000 | blazedit | 814.72 | 877.34 | 1057.78 | +7.69% | +20.57% | +29.83% | 6.900 | 8.267 | 10.539 |
| B4 | 391000 | speed_coding | 999.17 | 977.36 | 1084.36 | -2.18% | +10.95% | +8.53% | 4.562 | 4.577 | 5.011 |
| B4 | 391000 | speed_rag | 437.96 | 428.25 | 465.41 | -2.22% | +8.68% | +6.27% | 2.200 | 2.156 | 2.635 |
| B8 | 91000 | blazedit | 937.76 | 1018.57 | 1173.38 | +8.62% | +15.20% | +25.13% | 6.536 | 8.035 | 9.784 |
| B8 | 91000 | speed_coding | 1379.52 | 1287.57 | 1384.34 | -6.67% | +7.52% | +0.35% | 4.688 | 4.579 | 4.752 |
| B8 | 91000 | speed_rag | 488.49 | 481.12 | 529.91 | -1.51% | +10.14% | +8.48% | 2.060 | 2.037 | 2.515 |
| B8 | 291000 | blazedit | 969.54 | 1067.02 | 1219.76 | +10.05% | +14.31% | +25.81% | 7.030 | 8.828 | 10.575 |
| B8 | 291000 | speed_coding | 1351.07 | 1340.84 | 1379.27 | -0.76% | +2.87% | +2.09% | 4.740 | 4.665 | 4.926 |
| B8 | 291000 | speed_rag | 492.18 | 493.56 | 530.02 | +0.28% | +7.39% | +7.69% | 2.115 | 2.107 | 2.571 |
| B16 | 91000 | blazedit | 923.99 | 1007.61 | 1148.66 | +9.05% | +14.00% | +24.32% | 6.581 | 7.846 | 10.038 |
| B16 | 91000 | speed_coding | 1420.98 | 1416.52 | 1447.12 | -0.31% | +2.16% | +1.84% | 4.572 | 4.578 | 4.934 |
| B16 | 91000 | speed_rag | 460.23 | 461.51 | 471.90 | +0.28% | +2.25% | +2.53% | 2.044 | 2.028 | 2.374 |
| B16 | 291000 | blazedit | 931.58 | 1071.51 | 1197.64 | +15.02% | +11.77% | +28.56% | 6.907 | 8.771 | 10.958 |
| B16 | 291000 | speed_coding | 1338.05 | 1405.26 | 1394.39 | +5.02% | -0.77% | +4.21% | 4.795 | 4.774 | 4.808 |
| B16 | 291000 | speed_rag | 468.86 | 462.61 | 527.45 | -1.33% | +14.02% | +12.50% | 2.140 | 2.099 | 2.669 |

</details>

### Expanded H20 seed coverage

These are historical results from an earlier implementation, not measurements of `18660ef660`. The raw H20 JSON predates code-SHA/dirty-tree provenance and still contains the retired `corpus_key_mode` field. Do not combine its win rates with the current RTX matrix or treat it as final-code performance evidence.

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

The change isolates candidate lookup and routing in suffix/hybrid speculators. Scheduler changes are limited to carrying final trimmed lengths, corpus exclusion IDs, and structured-output request IDs. Finished responses are ingested once with their actual committed length. The first warmup pass retains its corpus for the second pass, and `route_index` is not specialized by Triton. Identical-tail candidates are excluded from routing comparison feedback, PCP and trace replay are rejected explicitly, and runner shutdown releases the splice reference. Internal-error responses are excluded from corpus ingestion. The sampling probe checks the first genuinely different draft position, later accepted/rejected positions, actual verification coverage, and finite logprobs. The random K15 test separately requires at least ten native and ten target rejected-after pairs; low-frequency categories in other scenarios remain explicitly marked as insufficient rather than counted as fully validated.

The shared corpus physically retains a short prompt context alongside completed responses, but that context is used only for matching and cannot become a draft. It is not a tenant or security boundary. Deployments with mutually untrusted users must disable splice or set `suffix_decoding_corpus_tokens=0`, or isolate them in separate engines; this change does not add cache-salt or LoRA namespaces. Corpus capacity and dense history memory are bounded by configuration, with dense history additionally requiring `max_num_seqs * max_model_len * 4` bytes plus corpus, per-token document metadata, and lookup scratch memory. Shared-corpus routing statistics can affect performance across otherwise unrelated traffic. Throughput gains remain workload-dependent, so the feature stays opt-in rather than changing default speculation behavior. These limitations and all unsupported configurations are documented in the rendered speculative-decoding guide.

A [2026-12-23 duplicate review](https://github.com/shijun-yin/vllm/blob/pr/suffix-splice-results/pr-deliverables/DUPLICATE_CHECK.md) of open, closed, and merged vLLM PRs (`suffix splice`, `splice suffix`, `DFlash suffix`, `hybrid suffix decoding`, and `cross-request speculative`) found no existing model/suffix splicing implementation. Direct overlaps are disclosed rather than treated as duplicates: #73616 moves suffix-corpus admission to frontend-approved, output-only token spans. It shares this PR's ingestion path but does not implement hybrid draft routing or splicing. If #73616 lands first, this PR must reuse its approved-token admission path and remove duplicate ingestion. #71053 adds cache-salt/LoRA corpus namespaces and remains an orthogonal isolation change that must be preserved on rebase. #72115 independently bounds the standalone suffix scan grid and adds early exit/chunked finalization; `_num_scan_blocks` overlaps only its grid-bounding scope, and the unstable chunked-finalization experiment was reverted here. #72422 batches DFlash context-KV writes, #76903 changes GDN verification-state stores, and #74201 adds a grammar drafter; none performs suffix splicing. #24344 was a closed, unmerged multi-drafter ngram-EAGLE design, whereas this change publishes one spliced linear draft. #25784 is the merged suffix-decoding foundation reused here, and #9522 concerns unrelated FIM completions. AI assistance was used for implementation, tests, validation, and PR preparation; the human submitter must review every changed line and rerun the relevant tests before submission.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill.
- [x] AI assistance was used during the creation of this PR.
- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Static, CPU, GPU, sync/async, multi-model, and staged sampling validation completed; scope limitations and the reference performance version are disclosed.
- [x] **Code Quality and Style:** Documentation and examples are included.
- [x] **Pull Request Contents:** Commands, raw summaries, benchmark ranges, tradeoffs, AI assistance, and duplicate-work checks are included.
</details>
