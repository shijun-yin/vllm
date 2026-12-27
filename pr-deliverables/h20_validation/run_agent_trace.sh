set -euo pipefail
ROOT=/root/qwen35-9b-deploy
OUT=$ROOT/results/agent-trace-qwen-18660
PY=$ROOT/.venv/bin/python
mkdir -p "$OUT"
for mode in n l s; do
    "$PY" "$ROOT/h20_validation/agent_trace_replay.py" \
        --mode "$mode" --output "$OUT/$mode.json" > "$OUT/$mode.log" 2>&1
done
echo "AGENT_TRACE_DONE"
