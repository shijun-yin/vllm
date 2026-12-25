# Validation status — 2dc0c9f775 (WIP)

## Completed

- D1/D2 removed the unused query dispatch and duplicate post-early-exit checks.
- D3/D5/R1 simplified publication, quality-gate configuration, and draft-vector reads.
- D4 removed reflection fallbacks covered by base-class and constructor invariants.
- R5/R6 shared real kernel fixtures and removed duplicate sampling/greedy bookkeeping without changing thresholds.
- The current kernel suite passes `58 passed in 17.75s`; raw log: `h20_results/p32-simplified-kernels.log`.
- MTP, standard DFlash, DFlash2 single/double request, and string-stop E2E pass across the staged runs and an isolated retry. Standard DFlash first failed initialization because no KV cache blocks were available, then passed alone (`h20_results/p32-dflash-memory-retry.log`). No tolerance or skip was added.
- All 27 sampling CPU checks and four DFlash2 comparator CPU checks pass on the simplified commit.
- C1 is corrected by unrounded aggregation: hot S/L 22/24, hot S/N 23/24, all nine mean S/N cells positive; cold S/L is negative in 11/24 pairs.
- C2 accepts legal G0/G3, optional-warmup, and zero-draft records with atomic write/read validation. Strict N/L/S still rejects disabled warmup, invalid configuration, N/L swaps, and wrong code. Invalid arguments fail before model loading.
- The previous current-code kernel evidence is retained separately (`p31-current-hybrid-suffix.log`, 57 passed at `80c92491a3`).

## Open validation

The real-model sampling suite has not run on `2dc0c9f775`; the user paused E2E. Random K15 evidence at `80c92491a3` remains reference-only. No new N/L/S matrix was run for the simplification, and no performance improvement is claimed. The existing 24-result matrix at `80c92491a3` is valid reference evidence, not a measurement of this candidate.

Do not submit this WIP as a final PR before the user allows the remaining real-model validation and it passes.

## Patch

- Target: `2dc0c9f775ec57520b97d6d151d5e4b0a0c7005c`
- Target tree: `0e15bd5627920cca178868d615562d2275ad0017`
- Patch SHA-256: `d3b0df57aaabe65969ba974487ddbf4ac316d4a04e66c494844ca48837c11637`
- Applying the patch to clean `fcdb8ddb8c` produces exactly the target tree.
- The simplification removes 208 net lines relative to `80c92491a3`; the full PR has 25 changed files, 3728 insertions, and 183 deletions.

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
- `pr-performance-nls-80c/PERFORMANCE.md`
