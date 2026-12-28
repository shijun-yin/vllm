# Validation status — f65fa2f61d (rebased onto f709689943)

## Completed

- D1–D5, R1, R5, and R6 are implemented. R2–R4 remain deferred because they involve slot/container ownership. The simplification removes 209 net lines relative to `80c92491a3` without changing thresholds or adding a performance claim.
- The current kernel suite passes `58 passed in 17.75s` on `2dc0c9f775`; later commits only adjust test fixtures or sampling coverage and do not change the production implementation. Raw log: `h20_results/p32-simplified-kernels.log`.
- MTP, standard DFlash, DFlash2 single/double request, and string-stop E2E pass across the staged runs and an isolated retry. The initial standard-DFlash initialization failure from unavailable KV cache is retained in `p32-simplified-e2e.log`; the isolated pass is in `p32-dflash-memory-retry.log`.
- All 13 sampling scenarios have parameter-matched staged evidence, not a single invocation: K3, fixed/random K15 in every default/batch-invariant and sync/async mode, and shutdown.
  - The initial staged run has 9 passes and four coverage-only failures, with no numerical or output assertion failures.
  - Fixed K15 default sync/async and BI sync pass after increasing independent requests to 1000/1000/4000. BI async retains 1000.
  - Random BI async uses 1000 requests with explicit exploration of both routes and reaches 85 native and 85 target rejected-after pairs, with zero maximum error.
- Random K15 uses route intervals 0/0/0/1 for default sync/default async/BI sync/BI async. The corresponding native and target rejected-after pairs are 33/33, 35/35, 42/42, and 85/85, sourced from P33/P33/P33/P35. Only BI async is a forced-exploration stress case; its default-route attempts had 9 and 6 visible positions and remain preserved as failures. All four selected reports have `unvalidated_categories=[]`, while the strict random rejected-after intersection remains empty and is not claimed as validated.
- All 27 sampling CPU checks and four DFlash2 comparator CPU checks pass. No threshold was lowered and no failure was hidden by a skip.
- Focused shared-state/security review confirms that corpus/history allocations are configuration-bounded, structured-output rows bypass splice, stop/abort-trimmed responses are excluded, and response candidates retain their source-document checks. Shared prompt context is match-only. The shared corpus is explicitly not a tenant/security boundary and does not inherit prefix-cache `cache_salt` or LoRA isolation; mutually untrusted deployments must disable it or use isolated engines.
- C1 uses unrounded aggregation: hot S/L 22/24, hot S/N 23/24, all nine mean S/N cells positive; cold S/L is negative in 11/24 pairs.
- C2 accepts legal G0/G3, optional-warmup, and zero-draft records with atomic write/read validation. Strict N/L/S still rejects disabled warmup, invalid configuration, N/L swaps, and wrong code. Invalid arguments fail before model loading.
- Current and historical 48 JSON results pass validation. The 24-result matrix at `80c92491a3` remains reference evidence, not a performance measurement of the simplified implementation.

## Patch

- Target: `f65fa2f61d12c37ae0f2047c5d54fe327361ba74`
- Target tree: `49ef2ee0a9c8e67f51e2b970e31a0f2cc0062e86`
- Patch SHA-256: `f12961ce47d305506ea733c6ec7f2c36c71e548bd880fb92c404b4bf940fd6ea`
- Applying `suffix-splice-upstream-f709689943.patch` to clean `f709689943` produces exactly the target tree.
- Full diff: 24 changed files, 2421 insertions, and 168 deletions. The H20 matrix was measured at `18660ef660`; the full-dataset matrix was measured at `64de21cd03`; the final agent replay uses `f65fa2f61d`.
- Rebased regression: `29 passed, 832 deselected in 55.61s` for configuration, `58 passed in 22.44s` for kernels, and `386 passed, 3 deselected in 144.53s` for scheduler.
- Rebased real-model DFlash/string-stop E2E: `2 passed, 12 deselected in 275.20s`. On the local 16 GB GPU, only the test resource limit changed from 0.9 to 0.98 to accommodate the current main warmup/KV accounting; all correctness and output assertions remained unchanged. Raw logs: `h20_results/rebased-64de-*.log`.
- Ruff 0.17.2 check and format passed for all 21 changed Python files on `64de21cd03`; both files changed by `f65fa2f61d` pass again on the final target.
- Strict sync validation exposed a k=0 host synchronization in `last_valid[input_batch.idx_mapping] = 0`. The new regression failed before the fix with missing `_hybrid_invalidate_kernel` (`rebased-64de-zero-k-before.log`) and the fixed hybrid/suffix suite passes `59 passed in 14.45s` (`rebased-64de-sync-fix-kernels.log`). The pre-fix agent L path failed with `GPU<->CPU sync detected`; the fixed N/L/S functional replay completed all 24 turns per mode without sync errors.
- Applicable pre-commit hooks pass on the rebased source. `check-label-rules` reports an unrelated existing `label-structured-output` rule targeting the absent `benchmarks/structured_schemas/`; the PR does not modify that rule or data. Shellcheck/pip-compile have no matching changed files. A CRLF-only failure in the validation copy's Docker graph hook was corrected in the copy and the hook then passed; no production file was changed.

## Current H20 rerun — completed

- The rerun uses `18660ef660357f9c288221f4517c9e9e761e4299` with an explicit `PYTHONPATH` and a resolved-path assertion for the final worktree. An interrupted earlier attempt that imported `vllm-h20` is not evidence.
- Final-source configuration: `29 passed, 785 deselected in 13.56s`; kernels: `58 passed in 20.68s`. Raw logs: `h20_results/p36-final-config.log` and `h20_results/p36-final-kernels.log`.
- Standard DFlash and string-stop E2E: `2 passed, 12 deselected in 179.02s`. Raw log: `h20_results/p36-final-qwen-splice-e2e.log`.
- The single 13-scenario sampling invocation completed with `9 passed, 4 failed` in 1615.66 seconds. K3, random K15, and shutdown passed. All four fixed-prompt K15 cases failed before distribution checking because `corpus_observed` was zero; no numerical or output assertion failed in this invocation. The earlier staged passes remain historical evidence and do not make the current invocation green.
- Current random K15 native/target rejected-after pairs are 319/319, 319/319, 166/166, and 166/166 for default sync/default async/BI sync/BI async, with intervals 0/0/0/1. All four strict random rejected-after intersections remain empty. Raw log: `h20_results/p36-final-sampling.log`.
- MTP, DFlash2 single-request, and DFlash2 double-request each pass in isolated final-source processes: 149.30s, 136.09s, and 179.25s respectively. Raw logs are `h20_results/p36-final-mtp-e2e.log`, `p36-final-dflash2-b1-e2e.log`, and `p36-final-dflash2-b2-e2e.log`. A duplicate-orchestrator attempt caused two concurrent pytest instances and ended with failures/a teardown segfault; that invalid run is retained as `p36-final-extra-splice-e2e.log` and is not counted as a product failure or a pass.
- The fresh Qwen N/L/S matrix completed 24/24 results and 216 waves with Python 3.14.4, torch 2.14.0+cu132, the final resolved source path, and the standard CUDA test requirements. `PERFORMANCE.md` regenerates byte-identically; its SHA-256 is `fcda1ec5afb07b3c6953fc36aa34ba549c80ddee3197b5e59905cc9bc658659c`. Hot S/L and S/N each have 22/24 positive pairs, and 8/9 mean S/N groups are positive; B8 Coding is the only negative mean group at -4.71%. Raw artifacts: `pr-performance-h20-18660/`.
- A separate instrumented B8 Coding seed-291000 profile is archived in `h20-b8-coding-profile-18660/`. In that diagnostic run, N/L/S execute-model calls were 310/324/351, execute-model device time was 3204.9/3328.3/3576.9 ms, and inter-step gaps were 3567.1/3716.1/3983.3 ms. Direct suffix kernels were only a small part; S versus L added about 42 ms of host postprocessing and 35 ms of native-propose host time. This supports verification-round/scheduling and postprocessing overhead as the explanation for the negative B8 Coding operating point, not suffix-kernel scaling. Instrumentation changes timing and stochastic trajectories, so these values are mechanism evidence only and do not replace the formal matrix.
- Muse target and assistant files were fully downloaded to the 500 GB `/data` disk and validated against the pinned file tree, including sizes and safetensors headers. The DFlash2 assistant has `dflash_config.block_size=16`. The real-model splice smoke passed with 64 output tokens, accepted length 11.6667, and both local/corpus suffix observations and acceptances. Raw artifacts: `pr-performance-h20-muse-18660/muse-smoke.json` and `muse-smoke.log`.
- The Muse N/L/S matrix completed 24/24 results and 216 waves at 01:28:46 CST. `PERFORMANCE.md` regenerates byte-identically remotely and in local WSL; SHA-256 is `9df1e9ac48731a132d44a622b32d28c1f80014edf4ebb21ae7077cd97b047ecb`. Only 4/9 hot mean S/N groups are positive, with hot S/L 11/24 and S/N 10/24. Blazedit regresses at every measured batch size; RAG improves at B8/B16. These results are disclosed in full in `pr-performance-h20-muse-18660/PERFORMANCE.md` and do not support cross-model generalization.
- The final-target local Qwen full-dataset run completed 27/27 results with Python 3.14.4, no explicit request/engine seed, no shuffle, and one cold wave per unique prompt. It covers 21 Blazedit, 70 Coding, and 63 RAG prompts. Blazedit S/N is +12.76%/+11.89%/+10.02% at B4/B8/B16; Coding is -1.36%/-3.26%/+0.34%; RAG is +0.01%/+1.79%/-0.40%. Strict request/manifest validation and report generation passed. The validation copy's only non-production difference is the documented lint-script CRLF normalization. See `pr-performance-full-noseed-qwen-64de/PERFORMANCE.md`.
- A complete 24-turn `django-money` SWE-agent trace passed final-target N/L/S replay at `f65fa2f61d` with Python 3.14.4, matching prompts, no seed, prefix caching, and `VLLM_GPU_SYNC_CHECK=error`. N/L/S throughput was 114.20/125.19/129.77 tok/s and AL was 1.880/2.099/2.234; L/N was +9.63%, S/L +3.66%, and S/N +13.64%. All 72 turns completed and no log contains a GPU sync error. This is a single-trace result, not a general agent-workload claim. See `agent-trace-qwen-f65fa2/PERFORMANCE.md`.

## Remaining human work

No upstream PR has been created. Formal target `f65fa2f61d` consolidates the work into six functional commits on current main. Both final H20 Qwen and Muse matrices are complete at `18660ef660`; the RTX `80c92491a3` matrix and earlier H20 results remain historical/reference evidence and are labeled accordingly. The extended H20 sampling invocation has four fixed-prompt coverage failures and is not described as green. Muse's mixed and negative performance results are disclosed in the archive but intentionally excluded from the PR description.

- **Human accountability:** the submitter must review every changed line and rerun relevant tests as required by vLLM policy.
- **RFC/design issue:** [vllm-project/vllm#78386](https://github.com/vllm-project/vllm/issues/78386) was opened on 2026-12-28. It covers the 952-production-line design, overlap with #76995/#60615, MRV1/MRV2 direction, and the checkpoint-hosting question. At least one week of feedback was requested; design approval and maintainer direction remain pending.
- **Checkpoint hosting:** splice E2E uses `z-lab/Qwen3-4B-DFlash-b16`, which current main already uses elsewhere, so this PR adds no new checkpoint dependency. The existing checkpoint's approval and CI collection status are now explicitly raised in RFC #78386. A direct public collection query was blocked by the hosting endpoint, so maintainer confirmation is still required; do not describe the checkpoint as transferred or approved.
- **CI selection:** kernel tests are selected by `v1-spec-decode`; splice E2E remains under the existing ngram/suffix CI path, with source dependencies extended for the new runner/config paths. Local validation does not prove that upstream CI has run.
- **Serving validation:** real `vllm serve` / `vllm bench serve` completed N/L/S at `f65fa2f61d` with Python 3.14.4 and `VLLM_GPU_SYNC_CHECK=error`. Each mode completed 21/21 Blazedit requests with zero failures. N/L/S output throughput was 576.87/429.28/492.74 tok/s; L/N -25.59%, S/L +14.78%, and S/N -14.58%. This negative serving result is disclosed in `serve-bench-qwen-f65fa2/PERFORMANCE.md` and the PR description. A planned no-prefix-cache comparison was stopped at the user's request and is not evidence.

## Evidence

- `H20_FINAL_VALIDATION_PLAN.md`
- `H20_RUN_MANIFEST_18660.md`
- `pr-performance-h20-18660/PERFORMANCE.md`
- `h20_results/p36-final-config.log`
- `h20_results/p36-final-kernels.log`
- `h20_results/p36-final-qwen-splice-e2e.log`
- `h20_results/p36-final-sampling.log`
- `h20_results/p36-final-mtp-e2e.log`
- `h20_results/p36-final-dflash2-b1-e2e.log`
- `h20_results/p36-final-dflash2-b2-e2e.log`
- `h20_results/p27-a-fix-before.log`
- `h20_results/p27-sampling-cpu-checks.log`
- `h20_results/p27-dflash2-cpu-checks.log`
- `h20_results/p27-benchmark-protocol-checks.log`
- `h20_results/p28e-dflash2-native-comparison.log`
- `h20_results/p29-random-k15-current.log`
- `h20_results/p30-nls-current-resume.log`
- `h20_results/p31-c2-protocol-checks.log`
- `h20_results/p31-current-hybrid-suffix.log`
- `h20_results/p32-simplified-kernels.log`
- `h20_results/p32-simplified-e2e.log`
- `h20_results/p32-dflash-memory-retry.log`
- `h20_results/p33-current-sampling-e2e.log`
- `h20_results/p34-sampling-coverage-completion.log`
- `h20_results/p35-random-invariant-async-explore.log`
- `pr-performance-nls-80c/PERFORMANCE.md`
- `pr-performance-full-noseed-qwen-64de/PERFORMANCE.md`
- `agent-trace-qwen-f65fa2/PERFORMANCE.md`
- `h20_results/rebased-64de-zero-k-before.log`
- `h20_results/rebased-64de-sync-fix-kernels.log`
- `DUPLICATE_CHECK.md`
- `DUPLICATE_CHECK_2026-12-28.json`
- `RFC_DRAFT.md` (submitted as vllm-project/vllm#78386)
- `HUMAN_PR_CHECKLIST.md`
- `serve-bench-qwen-f65fa2/PERFORMANCE.md`
