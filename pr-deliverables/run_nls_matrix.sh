set -euo pipefail
export HF_HUB_OFFLINE=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
ROOT=/root/qwen35-9b-deploy
PY=${PY:-$ROOT/.venv/bin/python}
OUT=${OUT:-$ROOT/results/pr-performance-nls-80c}
RESUME=${RESUME:-0}
RUN_ID=${RUN_ID:-run-$(date +%Y%m%dT%H%M%S)-$$}
export BENCH_RUN_ID="$RUN_ID"
export TARGET_MODEL=${TARGET_MODEL:-$ROOT/models/Qwen3-4B-FP8}
export DRAFT_MODEL=${DRAFT_MODEL:-$ROOT/models/Qwen3-4B-DFlash-b16}
source "$(dirname "$0")/benchmark_manifest.sh"
mkdir -p "$OUT"

run_one() {
    batch="$1"
    seed="$2"
    name="$3"
    mode="$4"
    corpus="$5"
    reuse="$6"
    tag="b${batch}_s${seed}_${name}"
    if [[ "$reuse" == "1" ]]; then
        echo "NLS_SKIP $tag"
        return
    fi
    echo "NLS_START $tag $(date -Is)"
    "$PY" "$ROOT/h20_validation/benchmark_splice.py" \
        --family dflash \
        --mode "$mode" \
        --target-model "$TARGET_MODEL" \
        --draft-model "$DRAFT_MODEL" \
        --datasets blazedit,speed_coding,speed_rag \
        --num-prompts 16 \
        --prompt-offset 0 \
        --max-tokens 384 \
        --hot-rounds 2 \
        --batch-size "$batch" \
        --warmup-wave \
        --num-speculative-tokens 15 \
        --prefix-len 1 \
        --corpus-tokens "$corpus" \
        --temperature 0.8 \
        --top-p 1 \
        --top-k -1 \
        --gpu-memory-utilization 0.98 \
        --seed-base "$seed" \
        --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
    echo "NLS_DONE $tag $(date -Is)"
}

unit_reusable() {
    local batch="$1"
    local seed="$2"
    benchmark_can_reuse "$OUT/b${batch}_s${seed}_n.json" pure 0 "$batch" "$seed" 16 2 -1 &&
        benchmark_can_reuse "$OUT/b${batch}_s${seed}_l.json" splice 0 "$batch" "$seed" 16 2 -1 &&
        benchmark_can_reuse "$OUT/b${batch}_s${seed}_s.json" splice 65536 "$batch" "$seed" 16 2 -1
}

run_unit() {
    batch="$1"
    seed="$2"
    order="$3"
    reuse=0
    if unit_reusable "$batch" "$seed"; then
        reuse=1
        echo "NLS_REUSE b${batch}_s${seed}"
    else
        echo "NLS_RERUN b${batch}_s${seed}"
    fi
    for name in $order; do
        case "$name" in
            n) run_one "$batch" "$seed" n pure 0 "$reuse" ;;
            l) run_one "$batch" "$seed" l splice 0 "$reuse" ;;
            s) run_one "$batch" "$seed" s splice 65536 "$reuse" ;;
        esac
    done
}

run_unit 4 91000 "n l s"
run_unit 4 191000 "l s n"
run_unit 4 291000 "s n l"
run_unit 4 391000 "n l s"
run_unit 8 91000 "l s n"
run_unit 8 291000 "s n l"
run_unit 16 91000 "n l s"
run_unit 16 291000 "s n l"
echo "NLS_MATRIX_DONE $(date -Is)"
