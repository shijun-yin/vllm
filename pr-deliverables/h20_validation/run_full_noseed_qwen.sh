set -euo pipefail
ROOT=/root/qwen35-9b-deploy
PY=${PY:-$ROOT/.venv/bin/python}
OUT=${OUT:-$ROOT/results/pr-performance-full-noseed-qwen-18660}
export PYTHONPATH=$ROOT/vllm-pr-main
export HF_HUB_OFFLINE=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export BENCH_RUN_ID=${RUN_ID:-full-noseed-qwen-18660}
mkdir -p "$OUT"

run_one() {
    local batch=$1 dataset=$2 count=$3 name=$4 mode=$5 corpus=$6
    local tag="b${batch}_${dataset}_${name}"
    echo "FULL_START $tag $(date -Is)"
    "$PY" "$ROOT/h20_validation/benchmark_splice.py" \
        --family dflash \
        --mode "$mode" \
        --target-model "$ROOT/models/Qwen3-4B-FP8" \
        --draft-model "$ROOT/models/Qwen3-4B-DFlash-b16" \
        --datasets "$dataset" \
        --num-prompts "$count" \
        --prompt-offset 0 \
        --max-prompt-tokens 2688 \
        --max-model-len 3072 \
        --max-tokens 384 \
        --hot-rounds 0 \
        --batch-size "$batch" \
        --num-speculative-tokens 15 \
        --prefix-len 1 \
        --corpus-tokens "$corpus" \
        --temperature 0.8 \
        --top-p 1 \
        --top-k -1 \
        --gpu-memory-utilization 0.98 \
        --no-seed \
        --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
    echo "FULL_DONE $tag $(date -Is)"
}

run_dataset_order() {
    local batch=$1
    shift
    for name in "$@"; do
        case "$name" in
            n) run_one "$batch" blazedit 21 n pure 0 ;;
            l) run_one "$batch" blazedit 21 l splice 0 ;;
            s) run_one "$batch" blazedit 21 s splice 65536 ;;
        esac
    done
}

for batch in 4 8 16; do
    case "$batch" in
        4) order="n l s" ;;
        8) order="l s n" ;;
        16) order="s n l" ;;
    esac
    run_dataset_order "$batch" $order
    for dataset in speed_coding speed_rag; do
        if [ "$dataset" = speed_coding ]; then count=70; else count=63; fi
        for name in $order; do
            case "$name" in
                n) run_one "$batch" "$dataset" "$count" n pure 0 ;;
                l) run_one "$batch" "$dataset" "$count" l splice 0 ;;
                s) run_one "$batch" "$dataset" "$count" s splice 65536 ;;
            esac
        done
    done
done
echo "FULL_MATRIX_DONE $(date -Is)"
