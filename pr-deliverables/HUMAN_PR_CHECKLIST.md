# Human PR submission checklist

The implementation and automated validation are prepared, but vLLM requires human accountability. The following items intentionally remain unchecked for the human submitter.

- [ ] Review [RFC #78386](https://github.com/vllm-project/vllm/issues/78386), including maintainer direction on #76995, MRV1/MRV2, and `z-lab/Qwen3-4B-DFlash-b16` hosting/CI eligibility. Do not open the PR before the required design questions are resolved.
- [ ] Review every changed line. The formal diff is `f7096899436ed16da368e23166aa175aab414acc..f65fa2f61d12c37ae0f2047c5d54fe327361ba74`: 24 files, +2421/-168, including 952 production-line insertions across 14 `vllm/` files.

```bash
git -C C:/LLM/hybrid_spec/vllm-pr-candidate log --oneline f709689943..f65fa2f61d
git -C C:/LLM/hybrid_spec/vllm-pr-candidate diff f709689943..f65fa2f61d
```

- [ ] Personally run the relevant tests in the prepared environment. At minimum, rerun the changed hybrid/suffix suite and real-model splice E2E; run configuration and scheduler tests if the review changes their code. Performance measurements must use Python 3.14.4+ or 3.13.13+.

```bash
python -m pytest -q \
  tests/v1/spec_decode/test_hybrid_speculator.py \
  tests/v1/spec_decode/test_suffix_speculator.py
python -m pytest -vv -s \
  tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py \
  -k splice
python -m pytest -q tests/test_config.py -k suffix
python -m pytest -q tests/v1/core/test_scheduler.py
```

- [ ] Review the final evidence and negative results in `PR_DRAFT.md` and `VALIDATION_STATUS.md`. The extended sampling invocation has four fixed-prompt coverage failures; H20 B8 Coding is negative; unique Coding/RAG results change sign by batch; real serving Blazedit S/N is -14.58%. Do not delete or broaden claims beyond the evidence.
- [ ] Confirm the final serving results in `serve-bench-qwen-f65fa2/PERFORMANCE.md` and the linked server/client logs. These are one Blazedit workload at concurrency 4, not a universal serving claim.
- [ ] Ensure the code remote still points to `f65fa2f61d12c37ae0f2047c5d54fe327361ba74` and the evidence remote includes the final serving update. If any code line changes, regenerate and independently reapply the patch and update all target SHA/tree/test/performance references.
- [ ] Create the upstream PR yourself only after the preceding items are complete. Use title `[Spec Decode][Perf] Add fixed-width GPU suffix splicing for DFlash` and the body in `PR_DRAFT.md`; preserve the AI-assistance disclosure and link RFC #78386.

Upstream compare URL:

https://github.com/vllm-project/vllm/compare/main...shijun-yin:vllm:pr/suffix-splice-main?expand=1
