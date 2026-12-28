# [RFC][Spec Decode] Fixed-width GPU suffix splicing for DFlash

## Motivation

DFlash drafting does not reuse response suffixes from the current request or completed requests. Repetitive code-editing, RAG, and coding-agent workloads therefore redraft text that is already available in request history. Standalone suffix decoding can reuse such text, but replacing the entire neural draft loses the target/model context and changes the serving tradeoffs.

Implementation and evidence are available for review:

- Source: https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-main
- Evidence: https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-results/pr-deliverables
- Current source commit: `f65fa2f61d12c37ae0f2047c5d54fe327361ba74`

The implementation currently adds 952 production lines across 14 `vllm/` files, so we are requesting design feedback before opening a PR. It is opt-in and disabled by default.

## Proposed Change

Add `suffix_hybrid_mode="splice"` to the existing DFlash/hybrid speculative-decoding path:

- Preserve a native DFlash prefix and replace only the remaining fixed-width tail with a suffix candidate from request-local history or a bounded cross-request corpus.
- Reuse per-position suffix/native acceptance feedback to select between the two tails. Keep the model's linear draft width and standard rejection verification rather than introducing adaptive or wide verification.
- Perform lookup, ranking, route publication, and feedback updates on GPU. Structured-output rows remain on native drafts.
- Carry scheduler-trimmed response lengths and exclusion IDs through completion ingestion. Exclude stop/abort-trimmed or otherwise ineligible responses and release resources on shutdown.
- Restrict shared candidates to response tokens from the same current document. Prompt tokens are matching context only and cannot become drafts.
- Bound corpus and dense-history memory by configuration. Document that the shared corpus is not a tenant/security boundary and does not inherit prefix-cache `cache_salt` or LoRA namespaces; mutually untrusted deployments must disable it or isolate engines.
- Reject unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, PP, PCP, and DCP configurations explicitly.

### Relationship to existing work

- #76995 adds a suffix → draft-model cascade with request-level suffix/fallback and wide 32/64-token verification windows. Splice instead preserves a model prefix, replaces the tail using per-position acceptance history, and retains fixed linear width. The designs directly overlap. Should they remain separate policies, share a common candidate/routing interface, or be combined? We do not claim that splice is the only hybrid suffix/model approach.
- #60615 performs request-local n-gram lookup before single-request MTP and can skip neural decode steps on full matches. Its routing and serving constraints differ, but its lookup/model integration may offer reusable pieces.
- #73616 changes suffix-corpus admission. If it lands first, splice should reuse the approved-token admission path rather than duplicate ingestion.
- #72115 bounds the standalone suffix scan grid; #71053 adds cache-salt/LoRA namespaces; #66658 and #66776 cover lossy-verifier and dynamic-K safeguards. Their semantics should be preserved during rebase.
- #25784 is the merged suffix-decoding foundation reused here.

### Questions for maintainers

1. Is fixed-width, acceptance-routed tail splicing a useful policy alongside #76995, or should this work be redirected into that implementation?
2. Is the opt-in lifecycle/configuration boundary appropriate for the existing DFlash hybrid speculator, including the minimal scheduler/model-runner integration?
3. The implementation follows the current DFlash MRV1 path. Is that acceptable while MRV1 is deprecated, or must this feature target MRV2 before review?
4. Are the documented shared-corpus isolation requirements sufficient until #71053-style namespaces are available?

## Feedback Period

At least one week. We will not open the upstream PR until the design overlap and MRV1/MRV2 direction are resolved and the human submitter has completed the required review.

## CC List

Please suggest the appropriate spec-decode/DFlash maintainers and the authors of #76995 and #60615 for routing and reuse feedback.

## Any Other Things

### Validation and performance evidence

The current source has deterministic configuration, scheduler, kernel, and real-model DFlash/DFlash2/string-stop regression coverage. The final hybrid/suffix suite reports `59 passed in 14.45s`; a new zero-draft regression failed before the final synchronization fix and passes after it.

Using Python 3.14.4 on an RTX 5070 Ti, 154 unique unseeded prompts from Blazedit, Coding, and RAG were run without shuffle and with one cold wave. Full splice's throughput changes at B4/B8/B16 were:

- Blazedit: +12.76% / +11.89% / +10.02%
- Coding: -1.36% / -3.26% / +0.34%
- RAG: +0.01% / +1.79% / -0.40%

A complete 24-turn SWE-agent trace improved from 114.20 to 129.77 tok/s (+13.64%) on the final source. All N/L/S replay modes completed under `VLLM_GPU_SYNC_CHECK=error`. H20 repeated-request results and negative operating points are linked in the evidence archive. These are workload-specific results, not a claim of universal improvement.

### CI checkpoint hosting question

The splice E2E uses `z-lab/Qwen3-4B-DFlash-b16`, which current main already references elsewhere, so this change adds no new checkpoint dependency. Current test policy nevertheless says CI tests must not depend on personal-account checkpoints. Please confirm whether this existing checkpoint is already approved and included in the appropriate CI collection, or whether a maintainer needs to move it to a vLLM-owned organization before the E2E can run in CI. We cannot perform that organizational transfer ourselves.

AI assistance was used for implementation, tests, validation, and preparation. The human submitter will review every changed line and rerun relevant tests before opening the PR, as required by vLLM policy.
