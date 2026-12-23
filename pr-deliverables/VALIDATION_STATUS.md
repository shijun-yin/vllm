# Validation status — 6d62ca66a1

## Completed

- Affected-position CPU suite: `22 passed, 19 deselected in 9.77s`.
- Position/lifecycle checks now cover accepted-prefix visibility, nonnegative starts, length limits, lifecycle/output identity, strictly increasing rounds, and committed-position progression. Synthetic fixtures were corrected to use independent output objects and self-consistent accepted prefixes.
- Result validation now checks actual speculative configuration, per-request counts, spec metrics, and acceptance-length recomputation.
- All 24 Python 3.14.4 N/L/S JSON files pass the stricter validator and regenerate a byte-identical report. N/L file swaps and wrong-code inputs are rejected.
- Batch Invariant random K15 sync passed in 423.92s: multiple affected groups have nonzero statistical degrees of freedom, and `rejected_after:target` has 33 matches with zero maximum absolute logprob error.

## Open issue

Default-sync random K15 does **not** pass. At an affected position, target has 555/445 occurrences of token 18611/2303 while splice has 647/353, giving `p=2.657787456432995e-05`. The two tokens decode as `\n\n` and `\n`.

This may be a production sampling issue or a control/scheduling effect. It has not been isolated yet. Default async and the other random-suite configurations were not run before the user requested a pause. Do not describe the random suite as passing and do not submit the current branch as a final PR.

The production implementation is unchanged from `7702b96c4f`; the new `6d62ca66a1` commit changes only tests. Existing K3, fixed-prompt K15, and Python 3.14.4 performance evidence remains archived, but the new random result must be disclosed alongside it.

## Evidence

- `h20_results/p11-sampling-synthetic.log`
- `h20_results/p11-precommit-sampling.log`
- `h20_results/p11-k15-random-smoke-failed-distribution.log`
- `h20_results/p11-k15-random-invariant-smoke.log`
- `pr-performance-nls-py314/PERFORMANCE.md`
