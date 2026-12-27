# Upstream duplicate review — 2026-12-28

Searched the GitHub API for open, closed, and merged `vllm-project/vllm` PRs using `suffix splice`, `splice suffix`, `DFlash suffix`, `hybrid suffix decoding`, `cross-request speculative`, `suffix corpus`, `suffix automaton`, and `DFlash2 splice`. Raw query counts and current states are recorded in `DUPLICATE_CHECK_2026-12-28.json`. Broad results were manually filtered for actual suffix/model-draft routing overlap.

No PR was found with the same fixed-width, acceptance-routed tail-splice implementation. However, #76995 is a directly overlapping, open suffix-plus-neural-draft design and must not be omitted. Any upstream submission must explain the difference and consider composition or reuse before claiming novelty.

| PR | State | Relationship and required handling |
|---|---|---|
| [#76995](https://github.com/vllm-project/vllm/pull/76995) | Open | Adds a zero-host-sync suffix → draft-model cascade. It selects suffix on matching requests and falls back to neural drafting, with wide 32/64-token verify windows. Our splice instead preserves a model prefix and replaces the remaining tail using per-position acceptance history, retaining the model's fixed linear width. These are materially different but directly overlapping designs. Disclose and compare this PR before submission; do not present splice as the only hybrid suffix/model approach. |
| [#60615](https://github.com/vllm-project/vllm/pull/60615) | Open, draft | Adds request-local n-gram lookup before single-request MTP and skips neural decode steps on full matches. It is not suffix/cross-request splicing and uses different routing and serving constraints, but it is another lookup-plus-model design worth citing. |
| [#73616](https://github.com/vllm-project/vllm/pull/73616) | Open | Moves suffix-corpus admission to frontend-approved, output-only spans. Directly overlaps corpus admission, but not hybrid routing or suffix splicing. If it lands first, reuse its approved-token admission path and remove duplicate ingestion. |
| [#72115](https://github.com/vllm-project/vllm/pull/72115) | Open | Bounds the standalone suffix scan grid and adds early exit/chunked finalization. Only the grid-bounding scope overlaps `_num_scan_blocks`; reuse its helper on rebase if it lands first. |
| [#71053](https://github.com/vllm-project/vllm/pull/71053) | Open | Adds cache-salt and LoRA corpus namespaces. Orthogonal isolation work whose semantics must be preserved on rebase. |
| [#66658](https://github.com/vllm-project/vllm/pull/66658) | Open | Rejects lossy `fly`/`synthetic` verification with the shared suffix corpus. Splice already requires standard rejection verification, so there is no conflict. |
| [#66776](https://github.com/vllm-project/vllm/pull/66776) | Open | Honors scheduled dynamic K in the suffix speculator. Splice rejects dynamic speculative decoding; preserve that guard unless dynamic-K support is implemented deliberately. |
| [#52097](https://github.com/vllm-project/vllm/pull/52097) | Open | Adds a standalone suffix_gpu drafter for async scheduling, not a model/suffix combination. |
| [#72422](https://github.com/vllm-project/vllm/pull/72422) | Open | Batches native DFlash/DFlash2 context-KV writes. Does not perform suffix lookup or splicing. |
| [#76903](https://github.com/vllm-project/vllm/pull/76903) | Open | Changes GDN verification-state stores. Unrelated to suffix lookup and splicing. |
| [#74201](https://github.com/vllm-project/vllm/pull/74201) | Open | Adds native Grammar-as-a-Drafter. Different drafting mechanism. |
| [#73223](https://github.com/vllm-project/vllm/pull/73223) | Open | Prices adaptive verification cost. Different verification policy. |
| [#25784](https://github.com/vllm-project/vllm/pull/25784) | Merged | Suffix-decoding foundation reused by this change. |
| [#24344](https://github.com/vllm-project/vllm/pull/24344) | Closed, unmerged | Multi-drafter ngram-EAGLE design, not one spliced linear draft. |
| [#9522](https://github.com/vllm-project/vllm/pull/9522) | Open | FIM completions API support, unrelated. |

Conclusion: no exact duplicate was found, but proceed only with an explicit design comparison against #76995 and #60615. Also disclose the corpus-admission conflict with #73616 and compatibility requirements for #72115, #71053, #66658, and #66776. This is a coordination requirement, not a claim that the implementations are identical.
