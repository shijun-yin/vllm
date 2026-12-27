### Motivation

Native DFlash drafting does not reuse suffixes from the current request or completed requests. This change adds an opt-in GPU suffix lookup for repetitive code-editing, RAG, and coding-agent workloads while preserving the target's linear draft width and verification method. It is disabled by default and does not claim universal improvement across models or independent traffic.

### Modifications

- Adds `suffix_hybrid_mode="splice"` with request-local and optional cross-request history, disabled by default.
- Reuses suffix acceptance feedback to choose between native and suffix tails; structured-output rows stay on native drafts.
- Covers scheduler-trimmed corpus ingestion, stop/abort exclusion, request-slot lifecycle, and non-empty-corpus JIT warmup.
- Restricts shared candidates to response tokens from the same current document; prompt tokens are matching context only, and stale index entries are excluded before one-position-one-vote ranking.
- Explicitly rejects unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, pipeline parallelism, prefill context parallelism, and decode context parallelism.
- Updates the rendered speculative-decoding guide with configuration, memory bounds, security boundaries, and unsupported configurations.

### Result

Evidence archive: [raw results, logs, patch, and manifests](https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-results/pr-deliverables).

- Full-dataset, unique, unseeded Qwen requests on RTX 5070 Ti: Blazedit improves by +13.36%/+17.54%/+6.93% at B4/B8/B16; Coding and RAG are close to neutral and change sign by batch.
- H20 repeated-request Qwen matrix: 8/9 hot mean S/N groups improve; B8 Coding is -4.71%. All 24 N/L/S results and 216 waves pass strict manifest validation.
- A complete 24-turn SWE-agent trace improves from 110.72 tok/s with native DFlash to 120.47 tok/s with full splice (+8.82%).
- These are workload-specific results, not evidence that every model or request distribution benefits.

N means native DFlash/DFlash2, L means request-local splice, and S means request-local plus cross-request full splice. AL is accepted draft tokens per draft/verification round. AL explains the mechanism but is not used as a substitute for measured throughput.

### Validation

The formal PR target is `64de21cd03b0e996f52118e5bb459eb738b9e980`, rebased onto upstream main `f7096899436ed16da368e23166aa175aab414acc`. The performance matrices were measured at `18660ef660357f9c288221f4517c9e9e761e4299` before this final rebase. The current branch consolidates five functional commits and preserves splice behavior while incorporating current upstream changes. Extended experiments remain in the evidence archive rather than the formal merge gate.

| Check | Result |
|---|---|
| Configuration, rebased target | `29 passed, 832 deselected in 55.61s` |
| Hybrid/suffix kernels, rebased target | `58 passed in 22.44s` |
| Upstream distribution test collection | 4 tests collected |
| Standard DFlash and string-stop E2E, measured branch | `2 passed in 179.02s` |
| Standard DFlash and string-stop E2E, rebased target | `2 passed in 275.20s` |
| MTP E2E | `1 passed in 149.30s` |
| DFlash2, concurrency 1 / 2 | `1 passed in 136.09s` / `1 passed in 179.25s` |
| Scheduler regression, rebased target | `386 passed, 3 deselected in 144.53s` |
| PP/DCP/PCP configuration guards | `3 passed in 3.93s` |

Representative commands:

```bash
python -m pytest -q tests/test_config.py -k suffix
python -m pytest -q \
  tests/v1/spec_decode/test_hybrid_speculator.py \
  tests/v1/spec_decode/test_suffix_speculator.py
python -m pytest -vv -s \
  tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py \
  -k splice
```

The five splice E2E scenarios have independent final-source passes. A duplicate-orchestrator attempt that launched conflicting pytest instances is retained as an invalid run and is not counted as a product pass or failure. The rebased local DFlash/string-stop run changes only `gpu_memory_utilization` from 0.9 to 0.98 to fit the current main warmup/KV accounting on the 16 GB GPU; all correctness and output assertions are unchanged.

Ruff 0.17.2 check and format pass for all 21 changed Python files on the rebased target. Markdownlint, typos, Buildkite key/tethering, config validation, and applicable non-type hooks passed during pre-cleanup validation. The earlier `uv check` comparison reported the same 251 diagnostics on clean main and the PR. `git diff --check` passes. Applying `suffix-splice-upstream-f709689943.patch` to clean `f709689943` produces exactly the target Git tree `9b922a91a4cd0eaea57e1e641288c0ed67500a28`; see `PATCH_MANIFEST.json` for hashes.

The archived extended sampling experiment completed 9/13 scenarios in its final invocation. Four fixed-prompt K15 scenarios observed no shared-corpus match and exited before distribution checking; K3, random K15, and shutdown passed without numerical or output assertion failures. Earlier parameter-matched staged records and all failures remain archived. Formal validation relies on deterministic engineering regression and upstream distribution coverage, not a claim of mathematical distribution proof.

### Performance

#### Full-dataset, unique, unseeded Qwen requests

All 21 eligible Blazedit, 70 Coding, and 63 RAG prompts were run once on RTX 5070 Ti at `18660ef660`. The run sets no request or engine seed, preserves original dataset order without shuffling, and uses one cold wave with no warmup/hot repetition. Model loading is excluded; first-request runtime work is included. Raw per-request results: `pr-performance-full-noseed-qwen-18660/PERFORMANCE.md`.

| Batch | Dataset | Requests | L/N | S/L | S/N |
|---:|---|---:|---:|---:|---:|
| B4 | Blazedit | 21 | +19.02% | -4.76% | +13.36% |
| B4 | Coding | 70 | -6.28% | +5.18% | -1.42% |
| B4 | RAG | 63 | +0.04% | +2.08% | +2.11% |
| B8 | Blazedit | 21 | +16.07% | +1.27% | +17.54% |
| B8 | Coding | 70 | +2.02% | -0.97% | +1.04% |
| B8 | RAG | 63 | +6.15% | -5.47% | +0.34% |
| B16 | Blazedit | 21 | +7.04% | -0.10% | +6.93% |
| B16 | Coding | 70 | +1.28% | -2.71% | -1.47% |
| B16 | RAG | 63 | -0.39% | +0.84% | +0.45% |

Blazedit retains a positive S/N gain at every measured batch size. Coding and RAG are close to neutral under unique requests. The larger repeated-prompt hot gains below must not be applied to fresh independent traffic.

#### Complete SWE-agent trace

One `django-money` SWE-agent trajectory was replayed locally with all 24 assistant turns and original tool responses. Qwen regenerates each current assistant response, with no seed or shuffle and prefix caching enabled. Model loading is excluded from turn timings. This is one complete trace, not a cross-agent generalization claim. Raw per-turn records: `agent-trace-qwen-18660/PERFORMANCE.md`.

| Mode | Output tokens | Generation seconds | tok/s | AL |
|---|---:|---:|---:|---:|
| N | 3713 | 33.537 | 110.72 | 1.875 |
| L | 3761 | 31.722 | 118.56 | 2.097 |
| S | 3815 | 31.666 | 120.47 | 2.235 |

L/N is +7.09%, S/L is +1.61%, and S/N is +8.82%.

#### H20 repeated-request Qwen matrix

All 24 adjacent, order-rotated N/L/S runs completed on H20 at `18660ef660` with Python 3.14.4, torch 2.14.0+cu132, and matching clean-tree manifests. B4 uses seed bases 91000/191000/291000/391000; B8/B16 use 91000/291000. Each dataset uses 16 fixed prompts per wave, with one cold and two measured hot waves. Raw and per-seed results: `pr-performance-h20-18660/PERFORMANCE.md`.

| Batch | Dataset | Seeds | L/N | S/L | S/N |
|---:|---|---:|---:|---:|---:|
| B4 | Blazedit | 4 | +12.26% | +12.98% | +26.95% |
| B4 | Coding | 4 | -0.61% | +2.43% | +1.78% |
| B4 | RAG | 4 | -0.85% | +10.90% | +9.94% |
| B8 | Blazedit | 2 | +7.53% | +20.69% | +29.74% |
| B8 | Coding | 2 | -2.79% | -2.00% | -4.71% |
| B8 | RAG | 2 | -0.10% | +13.16% | +13.15% |
| B16 | Blazedit | 2 | +4.79% | +16.20% | +21.76% |
| B16 | Coding | 2 | +3.64% | +6.60% | +10.49% |
| B16 | RAG | 2 | +2.80% | +13.24% | +16.55% |

Hot S/L and S/N are positive in 22/24 pairs each; both S/N regressions are B8 Coding. A targeted B8 Coding profile attributes the negative operating point to verification/scheduling and postprocessing overhead rather than suffix-kernel scaling. Raw profile: `h20-b8-coding-profile-18660/`.

The earlier RTX `80c92491a3` matrix remains a historical reference, not a measurement of the simplified production implementation. It had positive mean hot S/N in all nine groups, including B4 Blazedit +27.77%, Coding +3.94%, and RAG +7.81%; see `pr-performance-nls-80c/PERFORMANCE.md`. Other earlier matrices and negative independent-prompt ablations remain in the evidence archive.

### Details and limitations

The change isolates candidate lookup and routing in suffix/hybrid speculators. Scheduler changes carry final trimmed lengths, corpus exclusion IDs, and structured-output request IDs. Finished responses are ingested once with their actual committed length. Internal-error and stop/abort-trimmed responses are excluded as appropriate, and runner shutdown releases splice resources.

The shared corpus physically retains a short prompt context alongside completed responses, but that context is used only for matching and cannot become a draft. It is not a tenant or security boundary. Deployments with mutually untrusted users must disable splice or set `suffix_decoding_corpus_tokens=0`, or isolate them in separate engines. This change does not add cache-salt or LoRA namespaces.

Corpus capacity and dense history memory are bounded by configuration. Dense history additionally requires `max_num_seqs * max_model_len * 4` bytes plus corpus, per-token document metadata, and lookup scratch memory. Shared-corpus routing statistics can affect performance across otherwise unrelated traffic. The feature therefore remains opt-in.

A [2026-12-23 duplicate review](https://github.com/shijun-yin/vllm/blob/pr/suffix-splice-results/pr-deliverables/DUPLICATE_CHECK.md) found no existing model/suffix splicing implementation. Direct overlaps are disclosed: #73616 changes suffix-corpus admission but does not implement hybrid routing; #71053 adds corpus namespaces; #72115 bounds the standalone suffix scan grid, while its unstable chunked-finalization experiment was reverted here; #72422, #76903, and #74201 address unrelated DFlash/GDN/grammar paths. #24344 was a closed multi-drafter design, whereas this change publishes one spliced linear draft. #25784 is the merged suffix-decoding foundation reused here.

AI assistance was used for implementation, tests, validation, and PR preparation. The human submitter must review every changed line and rerun relevant tests before submission.

---

<details>
<summary>Pull Request Checklist</summary>

- [x] I used vLLM's `/pr-checklist` skill.
- [x] AI assistance was used during the creation of this PR.
- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Static, CPU, GPU, sync/async, multi-model, unique-request, and agent-trace validation completed; scope limitations and negative results are disclosed.
- [x] **Code Quality and Style:** Documentation and examples are included.
- [x] **Pull Request Contents:** Commands, raw summaries, benchmark ranges, tradeoffs, AI assistance, and duplicate-work checks are included.
</details>
