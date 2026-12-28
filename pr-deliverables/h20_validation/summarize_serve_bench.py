import hashlib
import json
import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "SERVE_ROOT", "/root/qwen35-9b-deploy/results/serve-bench-qwen-f65fa2"
    )
)
CODE = "f65fa2f61d12c37ae0f2047c5d54fe327361ba74"
MODES = ("n", "l", "s")
results = {}
for mode in MODES:
    result = json.loads((ROOT / f"{mode}.json").read_text())
    assert result["completed"] == 21
    assert result["failed"] == 0
    assert not any(result.get("errors", []))
    assert result["num_prompts"] == 21
    assert result["max_concurrency"] == 4
    assert result["code_sha"] == CODE
    assert result["mode"] == mode
    assert result["python_version"] == "3.14.4"
    assert result["output_throughput"] > 0
    server_log = (ROOT / f"{mode}-server.log").read_text()
    assert "GPU<->CPU sync detected" not in server_log
    results[mode] = result

dataset_path = ROOT / "blazedit.jsonl"
dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
assert len({result["dataset_sha256"] for result in results.values()}) == 1
assert results["n"]["dataset_sha256"] == dataset_sha256
assert len(dataset_path.read_text().splitlines()) == 21

gains = {
    "L/N": results["l"]["output_throughput"] / results["n"]["output_throughput"] - 1,
    "S/L": results["s"]["output_throughput"] / results["l"]["output_throughput"] - 1,
    "S/N": results["s"]["output_throughput"] / results["n"]["output_throughput"] - 1,
}
lines = [
    "# vllm serve / vllm bench serve — Qwen Blazedit",
    "",
    f"Source: `{CODE}`, Python 3.14.4, RTX 5070 Ti. Each mode uses an independent `vllm serve` process with `VLLM_GPU_SYNC_CHECK=error`. N is native DFlash, L is request-local splice, and S is request-local plus shared-corpus splice.",
    "",
    f"Workload: 21 unique Blazedit prompts, original order, no seed or shuffle, raw completion prompts with the chat template skipped, maximum concurrency 4, up to 384 output tokens per request, prefix caching enabled, and the default max_num_batched_tokens. Dataset SHA-256: `{dataset_sha256}`. The runner is `../h20_validation/run_serve_bench.sh`; raw server/client logs and detailed JSON are in this directory.",
    "",
    "| Mode | Completed | Failed | Output tokens | Duration (s) | Output tok/s | Request/s | Mean TTFT (ms) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for mode in MODES:
    result = results[mode]
    lines.append(
        f"| {mode.upper()} | {result['completed']} | {result['failed']} | "
        f"{result['total_output_tokens']} | {result['duration']:.3f} | "
        f"{result['output_throughput']:.2f} | {result['request_throughput']:.3f} | "
        f"{result['mean_ttft_ms']:.2f} |"
    )
lines.extend(
    [
        "",
        f"- L/N output throughput: {100 * gains['L/N']:+.2f}%",
        f"- S/L output throughput: {100 * gains['S/L']:+.2f}%",
        f"- S/N output throughput: {100 * gains['S/N']:+.2f}%",
        "- Outputs are unseeded and may differ; this is a serving performance comparison, not an exact-output check.",
        "- This is one workload and one run per mode, not a multi-seed variability estimate or a cross-model generalization claim.",
        "",
    ]
)
(ROOT / "PERFORMANCE.md").write_text("\n".join(lines))
print("\n".join(lines[:18]))
