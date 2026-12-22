set -euo pipefail
export HF_HUB_OFFLINE=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
ROOT=/root/qwen35-9b-deploy
PY=$ROOT/.venv/bin/python
OUT=${OUT:-$ROOT/results/pr-cross-request-g0g3}
SEEDS=${SEEDS:-"91000 291000"}
mkdir -p "$OUT"

run_one() {
    seed="$1"
    name="$2"
    mode="$3"
    corpus="$4"
    history="$5"
    tag="b4_s${seed}_${name}"
    if [[ -f "$OUT/$tag.json" ]]; then
        echo "ABLATION_SKIP $tag"
        return
    fi
    extra=()
    if ((history >= 0)); then
        extra=(--history-offset "$history")
    fi
    echo "ABLATION_START $tag $(date -Is)"
    "$PY" "$ROOT/h20_validation/benchmark_splice.py" \
        --family dflash \
        --mode "$mode" \
        --datasets blazedit,speed_coding,speed_rag \
        --num-prompts 8 \
        --prompt-offset 0 \
        --max-tokens 384 \
        --hot-rounds 0 \
        --batch-size 4 \
        --warmup-wave \
        --num-speculative-tokens 15 \
        --prefix-len 1 \
        --corpus-tokens "$corpus" \
        --temperature 0.8 \
        --top-p 1 \
        --top-k -1 \
        --gpu-memory-utilization 0.98 \
        --seed-base "$seed" \
        "${extra[@]}" \
        --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
    echo "ABLATION_DONE $tag $(date -Is)"
}

for seed in $SEEDS; do
    if ((seed == 91000)); then
        run_one "$seed" native pure 0 -1
        run_one "$seed" local splice 0 -1
        run_one "$seed" g0 splice 65536 -1
        run_one "$seed" g3 splice 65536 8
    else
        run_one "$seed" g3 splice 65536 8
        run_one "$seed" g0 splice 65536 -1
        run_one "$seed" local splice 0 -1
        run_one "$seed" native pure 0 -1
    fi
done
echo "ABLATION_MATRIX_DONE $(date -Is)"
