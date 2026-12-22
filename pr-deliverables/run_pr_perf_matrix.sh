set -euo pipefail
export HF_HUB_OFFLINE=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
ROOT=/root/qwen35-9b-deploy
PY=$ROOT/.venv/bin/python
OUT=${OUT:-$ROOT/results/pr-performance}
CORPUS_TOKENS=${CORPUS_TOKENS:-65536}
mkdir -p "$OUT"

run_case() {
    batch="$1"
    seed="$2"
    order="$3"
    for mode in $order; do
        tag="b${batch}_s${seed}_${mode}"
        if [[ -f "$OUT/$tag.json" ]]; then
            echo "BENCH_SKIP $tag"
            continue
        fi
        echo "BENCH_START $tag $(date -Is)"
        "$PY" "$ROOT/h20_validation/benchmark_splice.py" \
            --family dflash \
            --mode "$mode" \
            --datasets blazedit,speed_coding,speed_rag \
            --num-prompts 16 \
            --max-tokens 384 \
            --hot-rounds 2 \
            --batch-size "$batch" \
            --warmup-wave \
            --num-speculative-tokens 15 \
            --prefix-len 1 \
            --corpus-tokens "$CORPUS_TOKENS" \
            --temperature 0.8 \
            --top-p 1 \
            --top-k -1 \
            --gpu-memory-utilization 0.98 \
            --seed-base "$seed" \
            --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        echo "BENCH_DONE $tag $(date -Is)"
    done
    "$PY" "$ROOT/h20_validation/summarize_results.py" \
        "$OUT/b${batch}_s${seed}_pure.json" \
        "$OUT/b${batch}_s${seed}_splice.json" \
        > "$OUT/b${batch}_s${seed}_summary.md"
}

for seed in 91000 191000 291000 391000; do
    if (( (seed / 100000) % 2 == 1 )); then
        run_case 4 "$seed" "pure splice"
    else
        run_case 4 "$seed" "splice pure"
    fi
done
for batch in 8 16; do
    run_case "$batch" 91000 "pure splice"
    run_case "$batch" 291000 "splice pure"
done
echo "BENCH_MATRIX_DONE $(date -Is)"
