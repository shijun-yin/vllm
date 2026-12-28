### Motivation

Native DFlash drafting does not reuse suffixes from the current request or completed requests. This change adds an opt-in GPU suffix lookup for repetitive code-editing, RAG, and coding-agent workloads while preserving the target's linear draft width and verification method. It is disabled by default and does not claim universal improvement across models or independent traffic.

Design and checkpoint coordination: [RFC #78386](https://github.com/vllm-project/vllm/issues/78386), including the relationship to #76995 and the MRV1/MRV2 migration question.

### Modifications

- Adds `suffix_hybrid_mode="splice"` with request-local and optional cross-request history, disabled by default.
- Reuses suffix acceptance feedback to choose between native and suffix tails; structured-output rows stay on native drafts.
- Covers scheduler-trimmed corpus ingestion, stop/abort exclusion, request-slot lifecycle, and non-empty-corpus JIT warmup.
- Restricts shared candidates to response tokens from the same current document; prompt tokens are matching context only, and stale index entries are excluded before one-position-one-vote ranking.
- Explicitly rejects unsupported adaptive verification, `prefill_context_kv_only`, watermarking, trace replay, DBO/microbatching, pipeline parallelism, prefill context parallelism, and decode context parallelism.
- Updates the rendered speculative-decoding guide with configuration, memory bounds, security boundaries, and unsupported configurations.

### Result

Evidence archive: [raw results, logs, patch, and manifests](https://github.com/shijun-yin/vllm/tree/pr/suffix-splice-results/pr-deliverables).

- Full-dataset, unique, unseeded Qwen requests on RTX 5070 Ti with Python 3.14.4: Blazedit improves by +12.76%/+11.89%/+10.02% at B4/B8/B16; Coding and RAG are close to neutral and change sign by batch.
- H20 repeated-request Qwen matrix: 8/9 hot mean S/N groups improve; B8 Coding is -4.71%. All 24 N/L/S results and 216 waves pass strict manifest validation.
- A complete 24-turn SWE-agent trace on the final target improves from 114.20 tok/s with native DFlash to 129.77 tok/s with full splice (+13.64%).
- Real `vllm serve` / `vllm bench serve` on 21 unique Blazedit prompts at concurrency 4 does **not** reproduce the offline gain: full splice is 492.74 tok/s versus 576.87 tok/s for native DFlash (-14.58%).
- These are workload-specific results, not evidence that every model or request distribution benefits.

N means native DFlash/DFlash2, L means request-local splice, and S means request-local plus cross-request full splice. AL is accepted draft tokens per draft/verification round. AL explains the mechanism but is not used as a substitute for measured throughput.

### Validation

The formal PR target is `f65fa2f61d12c37ae0f2047c5d54fe327361ba74`, rebased onto upstream main `f7096899436ed16da368e23166aa175aab414acc`. The branch consolidates the work into six functional commits. The full-dataset matrix was measured at `64de21cd03`; the H20 matrix was measured at `18660ef660357f9c288221f4517c9e9e761e4299` before the final rebase. The final commit changes only zero-draft feedback clearing and is covered by the kernel regression and final agent replay below. Extended experiments remain in the evidence archive rather than the formal merge gate.

| Check | Result |
|---|---|
| Configuration, rebased target | `29 passed, 832 deselected in 55.61s` |
| Hybrid/suffix kernels, final target | `59 passed in 14.45s` |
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

Ruff 0.17.2 check and format pass for all 21 changed Python files on the final target. Applicable pre-commit hooks pass, including markdownlint, typos, ty, Buildkite key/tethering, config validation, docstring checks, and dead-code checks. `check-label-rules` reports an unrelated existing `label-structured-output` rule targeting the absent `benchmarks/structured_schemas/` path; this PR does not modify that rule or its data. Shellcheck and pip-compile have no matching changed files. The earlier `uv check` comparison reported the same 251 diagnostics on clean main and the PR. `git diff --check` passes. Applying `suffix-splice-upstream-f709689943.patch` to clean `f709689943` produces exactly the target Git tree `49ef2ee0a9c8e67f51e2b970e31a0f2cc0062e86`; see `PATCH_MANIFEST.json` for hashes.

The final zero-draft regression failed before the fix because `_hybrid_invalidate_kernel` was absent, then passed as part of `59 passed in 14.45s`. Raw logs: `h20_results/rebased-64de-zero-k-before.log` and `rebased-64de-sync-fix-kernels.log`. The complete agent replay also passes with `VLLM_GPU_SYNC_CHECK=error`; the pre-fix L path had failed with `GPU<->CPU sync detected`.

The archived extended sampling experiment completed 9/13 scenarios in its final invocation. Four fixed-prompt K15 scenarios observed no shared-corpus match and exited before distribution checking; K3, random K15, and shutdown passed without numerical or output assertion failures. Earlier parameter-matched staged records and all failures remain archived. Formal validation relies on deterministic engineering regression and upstream distribution coverage, not a claim of mathematical distribution proof.

### Performance

#### Full-dataset, unique, unseeded Qwen requests

All 21 eligible Blazedit, 70 Coding, and 63 RAG prompts were run once on RTX 5070 Ti at `64de21cd03` with Python 3.14.4. The run sets no request or engine seed, preserves original dataset order without shuffling, and uses one cold wave with no warmup/hot repetition. Model loading is excluded; first-request runtime work is included. Raw per-request results: `pr-performance-full-noseed-qwen-64de/PERFORMANCE.md`.

| Batch | Dataset | Requests | L/N | S/L | S/N |
|---:|---|---:|---:|---:|---:|
| B4 | Blazedit | 21 | +11.28% | +1.33% | +12.76% |
| B4 | Coding | 70 | -1.11% | -0.25% | -1.36% |
| B4 | RAG | 63 | -1.16% | +1.19% | +0.01% |
| B8 | Blazedit | 21 | +9.91% | +1.79% | +11.89% |
| B8 | Coding | 70 | -3.59% | +0.34% | -3.26% |
| B8 | RAG | 63 | -1.81% | +3.67% | +1.79% |
| B16 | Blazedit | 21 | +9.08% | +0.86% | +10.02% |
| B16 | Coding | 70 | -1.08% | +1.44% | +0.34% |
| B16 | RAG | 63 | +1.49% | -1.86% | -0.40% |

Blazedit retains a positive S/N gain at every measured batch size. Coding and RAG are close to neutral under unique requests. The larger repeated-prompt hot gains below must not be applied to fresh independent traffic.

#### Real serving: `vllm serve` / `vllm bench serve`

Each mode used an independent server at `f65fa2f61d` with Python 3.14.4 and `VLLM_GPU_SYNC_CHECK=error`. The client sent 21 unique Blazedit prompts in original order, with no seed or shuffle, raw completion prompts, maximum concurrency 4, up to 384 output tokens, and prefix caching enabled. All modes completed 21 requests with zero failures. This is one run per mode, not a variability estimate. Raw results: `serve-bench-qwen-f65fa2/PERFORMANCE.md`.

| Mode | Output tokens | Duration (s) | Output tok/s | Request/s | Mean TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| N | 8064 | 13.979 | 576.87 | 1.502 | 537.05 |
| L | 8064 | 18.785 | 429.28 | 1.118 | 541.21 |
| S | 8064 | 16.366 | 492.74 | 1.283 | 461.15 |

L/N is -25.59%, S/L +14.78%, and S/N -14.58%. This real-serving negative result limits the offline Blazedit claim: shared-corpus splicing recovers throughput relative to request-local splice but does not beat native DFlash in this configuration. Prefix caching and batched-token settings differ from the offline matrix above, so the two configurations must not be treated as identical.

#### Complete SWE-agent trace

One `django-money` SWE-agent trajectory was replayed locally at `f65fa2f61d` with Python 3.14.4, all 24 assistant turns, and original tool responses. Qwen regenerates each current assistant response, with no seed or shuffle and prefix caching enabled. All N/L/S runs pass with `VLLM_GPU_SYNC_CHECK=error`. Model loading is excluded from turn timings. This is one complete trace, not a cross-agent generalization claim. Raw per-turn records: `agent-trace-qwen-f65fa2/PERFORMANCE.md`.

| Mode | Output tokens | Generation seconds | tok/s | AL |
|---|---:|---:|---:|---:|
| N | 3713 | 32.513 | 114.20 | 1.880 |
| L | 3761 | 30.041 | 125.19 | 2.099 |
| S | 3815 | 29.397 | 129.77 | 2.234 |

L/N is +9.63%, S/L is +3.66%, and S/N is +13.64%.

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

---

### Details

The change isolates candidate lookup and routing in suffix/hybrid speculators. Scheduler changes carry final trimmed lengths, corpus exclusion IDs, and structured-output request IDs. Finished responses are ingested once with their actual committed length. Internal-error and stop/abort-trimmed responses are excluded as appropriate, and runner shutdown releases splice resources.

The shared corpus physically retains a short prompt context alongside completed responses, but that context is used only for matching and cannot become a draft. It is not a tenant or security boundary. Deployments with mutually untrusted users must disable splice or set `suffix_decoding_corpus_tokens=0`, or isolate them in separate engines. This change does not add cache-salt or LoRA namespaces.

Corpus capacity and dense history memory are bounded by configuration. Dense history additionally requires `max_num_seqs * max_model_len * 4` bytes plus corpus, per-token document metadata, and lookup scratch memory. Shared-corpus routing statistics can affect performance across otherwise unrelated traffic. The feature therefore remains opt-in.

A [2026-12-28 duplicate review](https://github.com/shijun-yin/vllm/blob/pr/suffix-splice-results/pr-deliverables/DUPLICATE_CHECK.md) found no identical fixed-width, acceptance-routed tail-splice implementation. The closest open work is #76995, which cascades suffix and neural drafting with wide verify windows; this PR instead retains a model prefix and replaces the tail using per-position acceptance history at the model's fixed width. This is a direct design overlap that should be coordinated rather than presented as unrelated work. #60615 separately combines request-local n-gram lookup with single-request MTP. #73616 changes suffix-corpus admission, #71053 adds corpus namespaces, and #72115 bounds the standalone suffix scan; their semantics must be preserved on rebase. #66658 and #66776 cover lossy-verifier and dynamic-K safeguards, while #72422, #76903, and #74201 address unrelated DFlash/GDN/grammar paths. #24344 was a closed multi-drafter design, and #25784 is the merged suffix-decoding foundation reused here.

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
