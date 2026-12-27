# Final H20 validation plan — 18660ef660

## Scope

Run once on the final code `18660ef660357f9c288221f4517c9e9e761e4299`; do not change production code during the run. Existing H20 results remain historical until this plan completes. Qwen correctness, sampling, and performance have priority. Muse downloads may proceed concurrently on the network, but Muse must not occupy the GPU or start its tests until all Qwen results are complete.

The run has three independent parts:

1. Configuration, kernel, and real-model correctness.
2. Parameter-matched K3/K15 sampling and shutdown validation.
3. A fresh 24-result N/L/S performance matrix.

Do not claim performance improvement from code simplification before the new matrix exists. Do not mix these results with the RTX or historical H20 tables.

## Fixed inputs

- Primary target: `Qwen/Qwen3-4B-FP8`; primary draft: `z-lab/Qwen3-4B-DFlash-b16`.
- Second independent target: `meta-models/Muse-Glimmer-1.5-30B`; matching DFlash2 draft: `meta-models/Muse-Glimmer-1.5-30B-assistant`, confirmed K=16 in the earlier experiment. Run Muse only after the primary Qwen validation, with separate output directories and manifests.
- The previous Muse target download stopped at approximately 19 GB and was never validated. Existing files are partial-resume inputs only. Verify complete configs, indexes, and shards before the smoke; do not run from an incomplete download.
- Both use K=15 runtime proposals (block size 16), greedy drafts, and standard rejection sampling.
- Prefix 1, minimum match 4, maximum depth 24, corpus 65536 tokens.
- Sampling: 1000 requests per engine, seeds 0–999, temperature 0.8, top_k=-1, max output 48 for random K15, logprobs=3.
- Random route intervals: default sync/async and BI sync use 0; only BI async uses 1.
- Performance: 16 prompts per dataset, max output 384, cold plus two hot waves, B4 seeds 91000/191000/291000/391000 and B8/B16 seeds 91000/291000.
- Use Python 3.14.4 for performance. If it is unavailable, prepare it before the matrix; do not silently substitute an older Python for final performance evidence.

## Preflight

Use the existing SSH key file directly; never print or copy its contents into logs.

```bash
H20_HOST=8.130.81.166
SSH_KEY=/path/to/_vllm_test1.pem
ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
  -o ConnectTimeout=15 root@$H20_HOST '
    hostname
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    df -h /data /root
    readlink -f /root/qwen35-9b-deploy/models
    ls /root/qwen35-9b-deploy/models
  '
```

Stop if authentication fails, the GPU is occupied, weights are incomplete, or the expected models are absent. Do not wait indefinitely for downloads or another user's GPU.

The environment root is `/root/qwen35-9b-deploy`. Following the user's storage confirmation, its `models` symlink resolves to `/data/qwen35-9b-deploy/models` on the 500 GB disk. The earlier `/mnt/old-root` copy was on the 100 GB old disk: all experiment models were copied to `/data`, compared with `diff -qr`, the symlink was atomically switched, and the old model copies were removed. Model downloads must retain the `/data` layout. Verify the real path and free space rather than assuming a disk size from the instance description.

## Code preparation

Use a new detached worktree so existing experiments remain untouched.

```bash
ROOT=/root/qwen35-9b-deploy
SOURCE=$ROOT/vllm-pr-main
FINAL=$ROOT/vllm-final-18660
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

For every test and benchmark process, set `PYTHONPATH="$FINAL"` and assert `Path(vllm.__file__).resolve() == Path("$FINAL/vllm/__init__.py")`. The pre-existing `.venv-h20` initially resolved to the old `vllm-h20` source tree; its interrupted run is invalid and must not be cited. `vllm-pr-main` is a symlink to the final worktree for the benchmark manifest. Test-only Hub IDs may be replaced with the identical downloaded local model directories during offline E2E execution, but both edited test files must be restored and `git status --porcelain` must be empty before performance collection.

Copy the current collection scripts from the result branch rather than reusing older local experiment scripts. Required files are `run_nls_matrix.sh`, `benchmark_manifest.sh`, `h20_validation/benchmark_splice.py`, `h20_validation/validate_benchmark_result.py`, and `summarize_nls_same_round.py`.

## Start Muse downloads without blocking Qwen

After the preflight and code preparation, start only the network download in the background. Reuse the existing downloader and preserve partial files; do not wait for it before starting Qwen.

```bash
HF_BIN=${HF_BIN:-$ROOT/.hf-venv/bin/hf}
test -x "$HF_BIN"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
mkdir -p "$ROOT/results"
(
  "$HF_BIN" download meta-models/Muse-Glimmer-1.5-30B-assistant \
    --local-dir "$ROOT/models/Muse-Glimmer-1.5-30B-assistant" --max-workers 8 &&
  "$HF_BIN" download meta-models/Muse-Glimmer-1.5-30B \
    --local-dir "$ROOT/models/Muse-Glimmer-1.5-30B" --max-workers 8
) > "$ROOT/results/muse-download-18660.log" 2>&1 &
MUSE_DOWNLOAD_PID=$!
```

This process must remain network-only. Do not start a second downloader for the same files. The previous target download was incomplete, so a downloader exit code alone is not sufficient: before the Muse smoke, verify that the configs, safetensors index, and every referenced shard exist and are nonempty.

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

Run only after the real-model output checks pass and no other process occupies the GPU. In the actual final-source rerun, the two primary Qwen E2E cases passed but four fixed-prompt K15 cases failed the shared-corpus observation assertion. The independent performance matrix may still be collected and clearly labeled with that incomplete sampling status; it must not be presented as a green correctness run.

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

### 4. Muse second-model validation

After all Qwen correctness, sampling, and performance results are complete, wait for the already-running download without shortening any Qwen measurement:

```bash
if ! wait "$MUSE_DOWNLOAD_PID"; then
  echo "Muse download failed; see $ROOT/results/muse-download-18660.log"
  exit 1
fi
```

Then verify the complete Muse weights and run a small real-model smoke before its own matrix. If the download failed or the files are incomplete, mark Muse incomplete and do not start its smoke or matrix.

```bash
MUSE_TARGET=$ROOT/models/Muse-Glimmer-1.5-30B
MUSE_DRAFT=$ROOT/models/Muse-Glimmer-1.5-30B-assistant
MUSE_OUT=$ROOT/results/pr-performance-h20-muse-18660
"$PY" "$ROOT/h20_validation/benchmark_splice.py" \
  --family dflash --mode splice \
  --target-model "$MUSE_TARGET" --draft-model "$MUSE_DRAFT" \
  --datasets blazedit --num-prompts 2 --max-tokens 32 --hot-rounds 0 \
  --batch-size 1 --warmup-wave --num-speculative-tokens 15 \
  --prefix-len 1 --corpus-tokens 65536 \
  --output "$MUSE_OUT/muse-smoke.json"
```

If the smoke passes, run the full second matrix without changing the Qwen artifacts:

```bash
OUT=$MUSE_OUT
RUN_ID=nls-h20-muse-18660
TARGET_MODEL=$MUSE_TARGET
DRAFT_MODEL=$MUSE_DRAFT
export OUT RUN_ID TARGET_MODEL DRAFT_MODEL
RESUME=0 PY="$PERF_PY" bash "$ROOT/run_nls_matrix.sh"
NLS_ROOT="$MUSE_OUT" \
NLS_CODE_SHA=18660ef660357f9c288221f4517c9e9e761e4299 \
NLS_RUN_ID=nls-h20-muse-18660 \
NLS_DEVICE_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader)" \
"$PERF_PY" "$ROOT/summarize_nls_same_round.py" > "$MUSE_OUT/PERFORMANCE.md"
unset OUT RUN_ID TARGET_MODEL DRAFT_MODEL
```

Apply the same 24-file/216-wave and manifest checks. If Muse is unavailable, unsupported, or incomplete, return its logs and mark the second model incomplete; never substitute an earlier download or the Qwen results.

## Result return and publication

Copy the primary JSON, logs, and generated report to local `pr-deliverables/pr-performance-h20-18660/`, and the second model's artifacts to `pr-deliverables/pr-performance-h20-muse-18660/`. Also return `muse-download-18660.log`, the consolidated correctness/sampling logs, and an execution manifest containing commands, commit, dependency hashes, timestamps, and exit codes.

Before publication:

- Re-run the validator locally against all 24 JSON files.
- Confirm `PERFORMANCE.md` regenerates byte-identically with the same environment fields.
- Add separate current-H20 tables for Qwen and Muse to `PR_DRAFT.md`; do not overwrite historical H20 or RTX reference tables.
- Keep the existing hot pair definitions: S/L 22/24 and S/N 23/24 apply only to the RTX `80c92491a3` matrix, not to the new H20 run until recomputed.
- If the run is incomplete, return all completed artifacts and mark the H20 section incomplete rather than filling gaps from history.

## Stop conditions

Stop without changing the experiment protocol if the host is unavailable, authentication fails, the GPU is occupied, models are missing, the worktree is dirty, or the wrong code is loaded. Return the partial logs before any retry. Only after this plan completes should the PR describe H20 as validated on the final implementation.
