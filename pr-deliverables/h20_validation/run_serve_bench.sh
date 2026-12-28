set -euo pipefail
ROOT=/root/qwen35-9b-deploy
PY=${PY:-$ROOT/.venv-py314/bin/python}
VLLM=${VLLM:-$ROOT/.venv-py314/bin/vllm}
OUT=${OUT:-$ROOT/results/serve-bench-qwen-f65fa2}
export PYTHONPATH=${VLLM_SOURCE:-$ROOT/vllm-rebased-64de}
export HF_HUB_OFFLINE=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export VLLM_GPU_SYNC_CHECK=error
mkdir -p "$OUT"

for mode in n l s; do
    spec='{"method":"dflash","model":"/root/qwen35-9b-deploy/models/Qwen3-4B-DFlash-b16","num_speculative_tokens":15,"suffix_decoding_max_tree_depth":24,"suffix_decoding_corpus_tokens":0}'
    if [ "$mode" != n ]; then
        spec='{"method":"dflash","model":"/root/qwen35-9b-deploy/models/Qwen3-4B-DFlash-b16","num_speculative_tokens":15,"suffix_decoding_max_tree_depth":24,"suffix_decoding_corpus_tokens":0,"suffix_hybrid_mode":"splice","suffix_hybrid_prefix_length":1}'
    fi
    if [ "$mode" = s ]; then
        spec='{"method":"dflash","model":"/root/qwen35-9b-deploy/models/Qwen3-4B-DFlash-b16","num_speculative_tokens":15,"suffix_decoding_max_tree_depth":24,"suffix_decoding_corpus_tokens":65536,"suffix_hybrid_mode":"splice","suffix_hybrid_prefix_length":1}'
    fi

    "$VLLM" serve "$ROOT/models/Qwen3-4B-FP8" \
        --host 127.0.0.1 --port 8000 \
        --language-model-only \
        --max-model-len 3072 \
        --max-num-seqs 4 \
        --gpu-memory-utilization 0.98 \
        --enable-prefix-caching \
        --speculative-config "$spec" \
        > "$OUT/$mode-server.log" 2>&1 &
    server_pid=$!
    cleanup() {
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    }
    trap cleanup EXIT

    ready=0
    for _ in $(seq 1 120); do
        if "$PY" -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1)' 2>/dev/null; then
            ready=1
            break
        fi
        if ! kill -0 "$server_pid" 2>/dev/null; then
            tail -n 80 "$OUT/$mode-server.log"
            exit 1
        fi
        sleep 2
    done
    if [ "$ready" != 1 ]; then
        tail -n 80 "$OUT/$mode-server.log"
        exit 1
    fi

    "$VLLM" bench serve \
        --backend openai \
        --base-url http://127.0.0.1:8000 \
        --endpoint /v1/completions \
        --model "$ROOT/models/Qwen3-4B-FP8" \
        --dataset-name custom \
        --dataset-path "$OUT/blazedit.jsonl" \
        --num-prompts 21 \
        --custom-output-len 384 \
        --max-concurrency 4 \
        --request-rate inf \
        --disable-shuffle \
        --skip-chat-template \
        --temperature 0.8 \
        --top-p 1 \
        --top-k -1 \
        --save-result \
        --save-detailed \
        --metadata code_sha=f65fa2f61d12c37ae0f2047c5d54fe327361ba74 \
            mode="$mode" \
            dataset_sha256=de08c47a27cd6df842f7af6d2393fd6acf9f7632a71febaa00049a9806b4f9de \
            python_version=3.14.4 \
        --result-dir "$OUT" \
        --result-filename "$mode.json" \
        > "$OUT/$mode-bench.log" 2>&1

    "$PY" - "$OUT/$mode.json" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path) as f:
    result = json.load(f)
assert result["completed"] == 21, result.get("completed")
assert result["failed"] == 0, result.get("failed")
assert not any(result.get("errors", [])), result.get("errors")
assert result["code_sha"] == "f65fa2f61d12c37ae0f2047c5d54fe327361ba74"
print(path, "validated")
PY

    cleanup
    trap - EXIT
    printf 'SERVE_BENCH_DONE mode=%s\n' "$mode"
done
