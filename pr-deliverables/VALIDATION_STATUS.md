# Validation status — 18660ef660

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
- C1 uses unrounded aggregation: hot S/L 22/24, hot S/N 23/24, all nine mean S/N cells positive; cold S/L is negative in 11/24 pairs.
- C2 accepts legal G0/G3, optional-warmup, and zero-draft records with atomic write/read validation. Strict N/L/S still rejects disabled warmup, invalid configuration, N/L swaps, and wrong code. Invalid arguments fail before model loading.
- Current and historical 48 JSON results pass validation. The 24-result matrix at `80c92491a3` remains reference evidence, not a performance measurement of the simplified implementation.

## Patch

- Target: `18660ef660357f9c288221f4517c9e9e761e4299`
- Target tree: `3eceda6b3562ac991571ec4176f3f0d126a32909`
- Patch SHA-256: `1f4b241ed430517d2fed881a33903596ab55d25211f06c4059b994a4cb7c80b0`
- Applying the patch to clean `fcdb8ddb8c` produces exactly the target tree.
- Full diff: 25 changed files, 3728 insertions, and 183 deletions.

## Remaining human work

No upstream PR has been created. The human submitter must review every changed line and rerun relevant tests as required by vLLM policy. H20 and the `80c92491a3` N/L/S matrix remain historical/reference evidence and are labeled accordingly. A final H20 run is planned at `18660ef660`; see `H20_FINAL_VALIDATION_PLAN.md`. Qwen completes first; Muse resumes its previously incomplete download in parallel and starts testing only after Qwen and full-weight verification complete. No current-H20 result is claimed before that run completes.

## Evidence

- `H20_FINAL_VALIDATION_PLAN.md`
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
