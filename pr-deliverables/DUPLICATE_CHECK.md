# Upstream duplicate review — 2026-12-23

Searched the GitHub API for open, closed, and merged `vllm-project/vllm` PRs using `suffix splice`, `splice suffix`, `DFlash suffix`, `hybrid suffix decoding`, and `cross-request speculative`. Broad results were manually filtered for actual suffix/model-draft routing overlap.

No PR was found that implements the same model-draft suffix-splice design. The following related work must be disclosed and handled for compatibility.

| PR | State | Relationship and required handling |
|---|---|---|
| [#73616](https://github.com/vllm-project/vllm/pull/73616) | Open | Moves suffix-corpus admission to frontend-approved, output-only spans. Directly overlaps corpus admission, but not hybrid routing or suffix splicing. If it lands first, reuse its approved-token admission path and remove duplicate ingestion. |
| [#72115](https://github.com/vllm-project/vllm/pull/72115) | Open | Bounds the standalone suffix scan grid and adds early exit/chunked finalization. Only the grid-bounding scope overlaps `_num_scan_blocks`; reuse its helper on rebase if it lands first. |
| [#71053](https://github.com/vllm-project/vllm/pull/71053) | Open | Adds cache-salt and LoRA corpus namespaces. Orthogonal isolation work whose semantics must be preserved on rebase. |
| [#72422](https://github.com/vllm-project/vllm/pull/72422) | Open | Batches native DFlash/DFlash2 context-KV writes. Does not perform suffix lookup or splicing. |
| [#76903](https://github.com/vllm-project/vllm/pull/76903) | Open | Changes GDN verification-state stores. Unrelated to suffix lookup and splicing. |
| [#74201](https://github.com/vllm-project/vllm/pull/74201) | Open | Adds native Grammar-as-a-Drafter. Different drafting mechanism. |
| [#73223](https://github.com/vllm-project/vllm/pull/73223) | Open | Prices adaptive verification cost. Different verification policy. |
| [#25784](https://github.com/vllm-project/vllm/pull/25784) | Merged | Suffix-decoding foundation reused by this change. |
| [#24344](https://github.com/vllm-project/vllm/pull/24344) | Closed, unmerged | Multi-drafter ngram-EAGLE design, not one spliced linear draft. |
| [#9522](https://github.com/vllm-project/vllm/pull/9522) | Open | FIM completions API support, unrelated. |

Conclusion: proceed with the suffix-splice PR, but explicitly disclose the corpus-admission conflict with #73616 and compatibility requirements for #72115 and #71053.
