# Validation status — b34bcdf6ea (WIP)

## Completed in this round

- A1/A2 shared-corpus candidate fixes are implemented. Candidate starts and continuations must belong to the response of the same current document. Index document IDs, matched-source ownership, response eligibility, and one-position-one-vote are checked before ranking.
- The new prompt-drafting and stale-document tie regressions fail on `ca1ea7370b` as expected (`3 failed, 1 passed`). With the fix, all 40 suffix kernel tests and all 57 hybrid/suffix tests pass.
- B1/B2 CPU checks: `27 passed, 19 deselected`. Default now checks splice/native logprob drift and native/native_repeat drift, marks target-only checks as `structure_only`, and reports distribution groups as `distribution_unchecked` when no distribution assertion runs. Random K15 requires both native and target rejected-after coverage and separately reports the randomness/rejected-after/numerical-check intersection.
- B3 comparator CPU checks: `4 passed, 10 deselected`. DFlash2 batch comparison now checks common-prefix selected-token values and requires near-tie margins on both sides of a divergence. MTP and DFlash2 single-request pass; the two other splice E2E cases pass.
- C archive validation covers wave names, timestamp ordering, output throughput, draft counters, actual splice prefix/min-match, device, and warmup. All 24 original Python 3.14.4 results pass and regenerate a byte-identical report. Nine protocol mutations plus N/L swap and wrong-code inputs are rejected.
- D documentation now states that globally decayed sparse buckets can remain in cold-start routing; the quality threshold is not a hard guarantee for low-frequency buckets.
- Patch SHA-256 is `2bec43d4a28bcd1d030d2ecea14c1c813c79d6c14e13f11730105378bd2ac93e`. Applying it to clean `fcdb8ddb8c` produces target tree `5e272a0cc7e3cd8b6fe910fcbc75f84ebddbc452`, matching `b34bcdf6eaabc821e938b3991a5d167aa93efdc8`.

## Open validation issue

DFlash2 `max_num_seqs=2` is not resolved. The native/native_repeat comparison passes the current `0.1` check, but target/native diverges at position 34 with margins `0.125` and `0.12499994039535522`. The threshold was not widened to obtain a pass. The latest run only reordered the native baseline check first to establish this evidence.

The current-commit random K15 suite and N/L/S performance matrix have not run. Earlier random K15 results at `ca1ea7370b` and performance results at `7702b96c4f` remain archived, but they are not validation of this candidate. Do not submit the current branch as a final PR.

## Evidence

- `h20_results/p27-a-fix-before.log`
- `h20_results/p27-sampling-cpu-checks.log`
- `h20_results/p27-dflash2-cpu-checks.log`
- `h20_results/p27-benchmark-protocol-checks.log`
- `h20_results/p28-splice-e2e.log`
- `h20_results/p28b-splice-e2e-rerun.log`
- `h20_results/p28c-dflash2-batch.log`
- `h20_results/p28d-dflash2-native-repeat.log`
- `pr-performance-nls-py314/PERFORMANCE.md`
