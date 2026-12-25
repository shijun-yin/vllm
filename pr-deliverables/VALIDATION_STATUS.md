# Validation status — c8971a3aba

## Completed

- D1–D5, R1, R5, and R6 are implemented. R2–R4 remain deferred because they involve slot/container ownership. The simplification removes 209 net lines relative to `80c92491a3` without changing thresholds or adding a performance claim.
- The current kernel suite passes `58 passed in 17.75s` on `2dc0c9f775`; later commits only adjust test fixtures or sampling coverage and do not change the production implementation. Raw log: `h20_results/p32-simplified-kernels.log`.
- MTP, standard DFlash, DFlash2 single/double request, and string-stop E2E pass across the staged runs and an isolated retry. The initial standard-DFlash initialization failure from unavailable KV cache is retained in `p32-simplified-e2e.log`; the isolated pass is in `p32-dflash-memory-retry.log`.
- All 13 sampling scenarios have passing evidence: K3, fixed/random K15 in every default/batch-invariant and sync/async mode, and shutdown.
  - The initial staged run has 9 passes and four coverage-only failures, with no numerical or output assertion failures.
  - Fixed K15 default sync/async and BI sync pass after increasing independent requests to 1000/1000/4000. BI async retains 1000.
  - Random BI async uses 1000 requests with explicit exploration of both routes and reaches 85 native and 85 target rejected-after pairs, with zero maximum error.
- Random K15 has `unvalidated_categories=[]` throughout the staged evidence. Default sync/async have 30/30 and 37/37 native and target rejected-after pairs; BI sync has 47/47, and final BI async has 85/85. The strict random rejected-after intersection remains empty in every report and is not claimed as validated.
- All 27 sampling CPU checks and four DFlash2 comparator CPU checks pass. No threshold was lowered and no failure was hidden by a skip.
- C1 uses unrounded aggregation: hot S/L 22/24, hot S/N 23/24, all nine mean S/N cells positive; cold S/L is negative in 11/24 pairs.
- C2 accepts legal G0/G3, optional-warmup, and zero-draft records with atomic write/read validation. Strict N/L/S still rejects disabled warmup, invalid configuration, N/L swaps, and wrong code. Invalid arguments fail before model loading.
- Current and historical 48 JSON results pass validation. The 24-result matrix at `80c92491a3` remains reference evidence, not a performance measurement of the simplified implementation.

## Patch

- Target: `c8971a3aba7cc8f40bb823e531bf94ea24f615e7`
- Target tree: `34e6164a583e1c8d7c7f51ab74d8bc12f9bbfab1`
- Patch SHA-256: `814e73242963a55814bca177f9dc5112f439b180251c7d8da1d6165ad9167272`
- Applying the patch to clean `fcdb8ddb8c` produces exactly the target tree.
- Full diff: 25 changed files, 3727 insertions, and 183 deletions.

## Remaining human work

No upstream PR has been created. The human submitter must review every changed line and rerun relevant tests as required by vLLM policy. H20 and the `80c92491a3` N/L/S matrix remain historical/reference evidence and are labeled accordingly.

## Evidence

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
