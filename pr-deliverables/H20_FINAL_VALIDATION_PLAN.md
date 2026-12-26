# Final H20 validation plan — 18660ef660

## Scope

Run once on the final code `18660ef660357f9c288221f4517c9e9e761e4299`; do not change production code during the run. Existing H20 results remain historical until this plan completes.

The run has three independent parts:

1. Configuration, kernel, and real-model correctness.
2. Parameter-matched K3/K15 sampling and shutdown validation.
3. A fresh 24-result N/L/S performance matrix.

Do not claim performance improvement from code simplification before the new matrix exists. Do not mix these results with the RTX or historical H20 tables.

## Fixed inputs

- Target: `Qwen/Qwen3-4B-FP8`; draft: `z-lab/Qwen3-4B-DFlash-b16`.
- K=15, greedy drafts, standard rejection sampling.
- Prefix 1, minimum match 4, maximum depth 24, corpus 65536 tokens.
- Sampling: 1000 requests per engine, seeds 0–999, temperature 0.8, top_k=-1, max output 48 for random K15, logprobs=3.
- Random route intervals: default sync/async and BI sync use 0; only BI async uses 1.
- Performance: 16 prompts per dataset, max output 384, cold plus two hot waves, B4 seeds 91000/191000/291000/391000 and B8/B16 seeds 91000/291000.
- Use Python 3.14.4 for performance. If it is unavailable, prepare it before the matrix; do not silently substitute an older Python for final performance evidence.

## Preflight

Use the existing SSH key file directly; never print or copy its contents into logs.

```bash
H20_HOST=8.130.118.156
SSH_KEY=/path/to/_vllm_test1.pem
ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
  -o ConnectTimeout=15 root@$H20_HOST '
    hostname
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    df -h /data /root
    ls /data/root/qwen35-9b-deploy/models
  '
```

Stop if authentication fails, the GPU is occupied, weights are incomplete, or the expected models are absent. Do not wait indefinitely for downloads or another user's GPU.

The previous environment root was `/data/root/qwen35-9b-deploy`; verify it rather than assuming it exists.

## Code preparation

Use a new detached worktree so existing experiments remain untouched.

```bash
ROOT=/data/root/qwen35-9b-deploy
SOURCE=$ROOT/vllm-pr-main
FINAL=$ROOT/vllm-h20-final-18660
git -C "$SOURCE" status --porcelain
git -C "$SOURCE" fetch https://github.com/shijun-yin/vllm.git pr/suffix-splice-main
git -C "$SOURCE" worktree add --detach "$FINAL" 18660ef660357f9c288221f4517c9e9e761e4299
test -z "$(git -C "$FINAL" status --porcelain)"
test "$(git -C "$FINAL" rev-parse HEAD)" = 18660ef660357f9c288221f4517c9e9e761e4299
cd "$FINAL"
PY=${PY:-$ROOT/.venv-h20/bin/python}
PERF_PY=${PERF_PY:-$ROOT/.venv-py314/bin/python}
"$PY" --version
"$PERF_PY" --version
```

The current patch SHA-256 is `1f4b241ed430517d2fed881a33903596ab55d25211f06c4059b994a4cb7c80b0`. If applying the patch instead of using the branch, independently verify the target tree is `3eceda6b3562ac991571ec4176f3f0d126a32909`.

Copy the current collection scripts from the result branch rather than reusing older local experiment scripts. Required files are `run_nls_matrix.sh`, `benchmark_manifest.sh`, `h20_validation/benchmark_splice.py`, `h20_validation/validate_benchmark_result.py`, and `summarize_nls_same_round.py`.

## Execution order

### 1. Static and kernel checks

```bash
HF_HUB_OFFLINE=1 $PY -m pytest -q tests/test_config.py -k suffix
HF_HUB_OFFLINE=1 $PY -m pytest -q \
  tests/v1/spec_decode/test_hybrid_speculator.py \
  tests/v1/spec_decode/test_suffix_speculator.py
```

Expected current parameter expansion is 58 kernel scenarios. Record the actual pytest output, commit, device, command, and exit code.

### 2. Real-model correctness and sampling

```bash
HF_HUB_OFFLINE=1 $PY -m pytest -q \
  tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py -k splice

HF_HUB_OFFLINE=1 $PY -m pytest -q -s \
  tests/v1/e2e/spec_decode/test_distribution_shift.py \
  -k "splice and (real_switch or random_switch or shutdown)"
```

Keep each log. Do not rerun only to hide a failure. Record whether each sampling record uses interval 0 or 1 and preserve any coverage-only failure separately from numerical/output failures.

### 3. Performance matrix

Run only after correctness passes and no other process occupies the GPU.

```bash
OUT=$ROOT/results/pr-performance-h20-18660
RUN_ID=nls-h20-18660
export OUT RUN_ID
RESUME=0 PY="$PERF_PY" bash "$ROOT/run_nls_matrix.sh"

NLS_ROOT="$OUT" \
NLS_CODE_SHA=18660ef660357f9c288221f4517c9e9e761e4299 \
NLS_RUN_ID=nls-h20-18660 \
NLS_DEVICE_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader)" \
"$PERF_PY" "$ROOT/summarize_nls_same_round.py" > "$OUT/PERFORMANCE.md"
```

Require 24 complete JSON files and 216 waves. Validate exact code SHA, clean tree, run ID, device, warmup, model/configuration manifests, wave order, output counts, draft counters, and recomputed throughput. Do not reuse old results unless `RESUME=1` accepts the entire matching unit.

## Result return and publication

Copy all JSON, logs, and the generated report to local `pr-deliverables/pr-performance-h20-18660/`. Also return the consolidated correctness/sampling logs and an execution manifest containing commands, commit, dependency hashes, timestamps, and exit codes.

Before publication:

- Re-run the validator locally against all 24 JSON files.
- Confirm `PERFORMANCE.md` regenerates byte-identically with the same environment fields.
- Add a separate current-H20 table to `PR_DRAFT.md`; do not overwrite historical H20 or RTX reference tables.
- Keep the existing hot pair definitions: S/L 22/24 and S/N 23/24 apply only to the RTX `80c92491a3` matrix, not to the new H20 run until recomputed.
- If the run is incomplete, return all completed artifacts and mark the H20 section incomplete rather than filling gaps from history.

## Stop conditions

Stop without changing the experiment protocol if the host is unavailable, authentication fails, the GPU is occupied, models are missing, the worktree is dirty, or the wrong code is loaded. Return the partial logs before any retry. Only after this plan completes should the PR describe H20 as validated on the final implementation.
