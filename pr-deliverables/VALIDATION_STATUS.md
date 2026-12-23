# Validation status — ca1ea7370b

## Completed

- Final affected-position CPU suite: `24 passed, 19 deselected in 11.44s`; the independently applied patch also passes `24 passed, 19 deselected in 11.23s`.
- Position/lifecycle checks cover accepted-prefix visibility, nonnegative starts, length limits, lifecycle/output identity, strictly increasing rounds, committed-position progression, and bounded stop/length terminal trimming. Async fully trimmed rounds require a terminal finish reason and remain bounded by the draft width.
- K3 real-switch sampling passes all four default/batch-invariant and sync/async configurations with the current checker. Fixed-prompt K15 also passes all four configurations in the final unified regression.
- Random K15 passes all four configurations with 1000 independent samples per engine. Every configuration has at least one genuine random distribution group and `unvalidated_categories=[]`.
  - Default sync: 17 visible and 17 target-paired `rejected_after` positions in the final hard-threshold run.
  - Default async: 40 visible and 40 target-paired `rejected_after` positions.
  - Batch-invariant sync/async: 46 visible and 46 target-paired `rejected_after` positions each, with zero maximum absolute logprob error.
- The earlier default-sync distribution difference was isolated to the default non-batch-invariant baseline. A native-only `max_num_seqs=256` versus `128` control changes token counts from 555/445 to 653/347 (`p=7.440168876962717e-06`) without splice. Native/target logprob drift also exactly matches splice/target drift in the affected positions. Distribution and numerical logprob-equivalence assertions therefore apply to batch-invariant runs; default runs still enforce real affected positions, finite logprobs, pairing coverage, random groups, and rejected-after target counts. Actual default errors and native baselines remain in the reports.
- Result validation checks actual speculative configuration, per-request counts, spec metrics, and acceptance-length recomputation. All 24 Python 3.14.4 N/L/S JSON files pass and regenerate a byte-identical report; N/L swaps and wrong-code inputs are rejected.
- Final patch SHA-256 is `056fa4ee62a7c091d3e5835ee5e3d088f4ab12fcaf46da32da80dd07af4f0b4b`. Applying it to clean `fcdb8ddb8c` produces target tree `111016d8c4c8749f425f5ff8ca02df10773c40a3`, matching `ca1ea7370b0dc8f0c6f8a24a0a59688653bbd9fa`, and collects all 12 real-switch cases.
- Ruff, formatting, typos, type checks, CI tethering, and other applicable pre-commit hooks pass on the final test file.

## Scope and remaining human work

The production implementation is unchanged from `7702b96c4f`; subsequent commits change tests only. Existing Python 3.14.4 performance evidence therefore remains applicable. Repeated-request corpus gains are supported, but independent same-domain request generalization is not established and is not claimed.

The branch is ready for human line-by-line review and submission. No upstream PR has been created. The human submitter must review the change and rerun the relevant tests as required by vLLM's contribution policy.

## Evidence

- `h20_results/p13-k15-random-default-sync-native-batch.log`
- `h20_results/p15-k15-random-default-sync-native-target.log`
- `h20_results/p20-k15-random-city-food-default-sync.log`
- `h20_results/p21-k15-random-city-food-remaining.log`
- `h20_results/p22-final-sampling-regression.log`
- `h20_results/p23-k3-stop-trim-regression.log`
- `h20_results/p25-k3-async-terminal-trim.log`
- `h20_results/p26-final-synthetic.log`
- `h20_results/p26-final-precommit.log`
- `h20_results/p26-patch-synthetic.log`
- `h20_results/p26-patch-collect.log`
- `pr-performance-nls-py314/PERFORMANCE.md`
