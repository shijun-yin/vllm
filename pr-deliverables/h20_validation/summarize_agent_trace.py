import json
import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "AGENT_ROOT", "/mnt/c/LLM/hybrid_spec/pr-deliverables/agent-trace-qwen-18660"
    )
)
CODE = os.environ.get("AGENT_CODE_SHA", "18660ef660357f9c288221f4517c9e9e761e4299")
MODES = ("n", "l", "s")
payloads = {mode: json.loads((ROOT / f"{mode}.json").read_text()) for mode in MODES}
for mode, payload in payloads.items():
    assert payload["complete"] is True
    assert payload["mode"] == mode
    assert payload["no_seed"] is True
    assert payload["shuffle"] is False
    assert payload["prefix_caching"] is True
    assert len(payload["turns"]) == 24
    assert payload["code_sha"] == CODE
assert len({payload["dataset_sha256"] for payload in payloads.values()}) == 1
assert len({payload["instance_id"] for payload in payloads.values()}) == 1
assert (
    len(
        {
            tuple(turn["prompt_sha256"] for turn in payload["turns"])
            for payload in payloads.values()
        }
    )
    == 1
)
assert (
    len(
        {
            tuple(turn["prompt_tokens"] for turn in payload["turns"])
            for payload in payloads.values()
        }
    )
    == 1
)


def metrics(payload):
    accepted = sum(
        turn["spec_metrics"].get("vllm:spec_decode_num_accepted_tokens", 0)
        for turn in payload["turns"]
    )
    drafts = sum(
        turn["spec_metrics"].get("vllm:spec_decode_num_drafts", 0)
        for turn in payload["turns"]
    )
    return {
        "seconds": payload["total_seconds"],
        "tokens": payload["total_output_tokens"],
        "tps": payload["output_tokens_per_second"],
        "al": accepted / drafts,
    }


values = {mode: metrics(payload) for mode, payload in payloads.items()}
gains = {
    "L/N": values["l"]["tps"] / values["n"]["tps"] - 1,
    "S/L": values["s"]["tps"] / values["l"]["tps"] - 1,
    "S/N": values["s"]["tps"] / values["n"]["tps"] - 1,
}
lines = [
    "# SWE-agent trace replay — Qwen",
    "",
    f"Trace: `{payloads['n']['instance_id']}` / `{payloads['n']['traj_id']}`, 24 assistant turns. Original assistant/tool history is preserved in the request prompts; Qwen regenerates each current assistant response. No seed or shuffle is used, prefix caching is enabled, and model loading is excluded from turn timings.",
    "",
    "| Mode | Output tokens | Generation seconds | tok/s | AL |",
    "|---|---:|---:|---:|---:|",
]
for mode in MODES:
    value = values[mode]
    lines.append(
        f"| {mode.upper()} | {value['tokens']} | {value['seconds']:.3f} | {value['tps']:.2f} | {value['al']:.3f} |"
    )
lines.extend(
    [
        "",
        f"- L/N throughput: {100 * gains['L/N']:+.2f}%",
        f"- S/L throughput: {100 * gains['S/L']:+.2f}%",
        f"- S/N throughput: {100 * gains['S/N']:+.2f}%",
        "- Outputs are unseeded and may differ; this is a performance replay, not an exact-output comparison.",
        "",
        "## Per-turn throughput",
        "",
        "| Turn | Prompt tokens | N tok/s | L tok/s | S tok/s |",
        "|---:|---:|---:|---:|---:|",
    ]
)
for turn in range(24):
    prompt_tokens = payloads["n"]["turns"][turn]["prompt_tokens"]
    lines.append(
        f"| {turn} | {prompt_tokens} | "
        + " | ".join(
            f"{payloads[mode]['turns'][turn]['output_tokens_per_second']:.2f}"
            for mode in MODES
        )
        + " |"
    )
lines.append("")
(ROOT / "PERFORMANCE.md").write_text("\n".join(lines))
print("\n".join(lines[:17]))
