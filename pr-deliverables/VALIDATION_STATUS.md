# Validation status — 80c92491a3

## Completed

- A1/A2 shared-corpus candidate fixes are implemented. Candidate starts and continuations must belong to the response of the same current document. Index document IDs, matched-source ownership, response eligibility, and one-position-one-vote are checked before ranking.
- The new prompt-drafting and stale-document tie regressions fail on `ca1ea7370b` as expected (`3 failed, 1 passed`). With the fix, all 40 suffix kernel tests and all 57 hybrid/suffix tests pass on `80c92491a3`; raw log: `h20_results/p31-current-hybrid-suffix.log` (`57 passed in 19.63s`, exit 0).
- B1/B2 CPU checks: `27 passed, 19 deselected`. Default checks splice/native and native/native_repeat logprob drift, marks target-only checks as `structure_only`, and marks unchecked distribution groups as `distribution_unchecked`. Random K15 requires both native and target rejected-after coverage and separately reports the randomness/rejected-after/numerical-check intersection.
- Current random K15 passes all four configurations with `unvalidated_categories=[]`:
  - Default sync: 30 native and 30 target rejected-after pairs.
  - Default async: 37 native and 37 target pairs.
  - Batch-invariant sync: 47 native and 47 target pairs.
  - Batch-invariant async: 14 native and 14 target pairs.
  - Default splice/native maximum logprob error is `1.1920923270736239e-07`; the native repeat baseline has the same magnitude. The random rejected-after intersection is empty in all four reports, so no random rejected-after distribution equivalence is claimed.
- B3 comparator CPU checks: `4 passed, 10 deselected`. DFlash2 batch compares splice directly with native and native/native_repeat, while target retains its original approximate comparison. DFlash2 single/double request, MTP, standard DFlash, and string-stop E2E all pass without widening the `0.1` bound.
- C archive validation covers wave names, timestamp ordering, output throughput, draft counters, actual splice prefix/min-match, device, and warmup. The generic path accepts G0, G3 with independent history, optional warmup, and legal zero-draft records; strict N/L/S still rejects disabled warmup, wrong device/configuration, N/L swaps, and wrong code. Invalid arguments fail before model loading. Current and original 24-result archives pass and regenerate reports with identical measurements and computed pair outcomes.
- D documentation states that globally decayed sparse buckets can remain in cold-start routing; the quality threshold is not a hard guarantee for low-frequency buckets.
- Current Python 3.14.4 N/L/S matrix completed all 24 runs at `80c92491a3` with matching manifests. Using unrounded pair ratios, hot S/L is positive in 22/24 pairs (both regressions on Coding), hot S/N is positive in 23/24, and all nine S/N means are positive. B4 S/N is +27.77% Blazedit, +3.94% Coding, and +7.81% RAG. Cold S/L is negative in 11/24 pairs; repeated-request gains are not generalized to independent traffic.
- Patch SHA-256 is `9268778890053cc98cc1ba45ddeb131f434dc36e4ab8c6a6a9809e4ef9af30a6`. Applying it to clean `fcdb8ddb8c` produces target tree `653b38b580497864754e6fc3f24a3fcd64e61d6c`, matching `80c92491a3cfc121f45af43e19f69969248a1fa2`.

## Scope and remaining human work

The branch is ready for human line-by-line review and submission. No upstream PR has been created. The human submitter must review the change and rerun relevant tests as required by vLLM's contribution policy. H20 results remain historical evidence from an earlier implementation and are not presented as current-code measurements.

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
- `pr-performance-nls-80c/PERFORMANCE.md`
- `pr-performance-nls-80c/VERIFIED_REPORT.md`
