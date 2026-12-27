import hashlib
import json
import os
from pathlib import Path

from h20_validation.validate_benchmark_result import validate_payload

ROOT = Path(os.environ.get("FULL_ROOT", "/root/qwen35-9b-deploy/results/pr-performance-full-noseed-qwen-18660"))
CODE = "18660ef660357f9c288221f4517c9e9e761e4299"
RUN_ID = "full-noseed-qwen-18660"
DEVICE = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
COUNTS = {"blazedit": 21, "speed_coding": 70, "speed_rag": 63}
MODES = {"n": "pure", "l": "splice", "s": "splice"}


def load(batch, dataset, mode):
    path = ROOT / f"b{batch}_{dataset}_{mode}.json"
    payload = json.loads(path.read_text())
    validate_payload(payload)
    assert payload["complete"] is True
    assert payload["code_sha"] == CODE
    assert payload["run_id"] == RUN_ID
    assert payload["code_dirty"] is False
    assert payload["device_name"] == DEVICE
    assert payload["no_seed"] is True
    assert payload["seed_base"] is None
    assert payload["warmup_wave"] is False
    assert payload["hot_rounds"] == 0
    assert payload["measurement_waves_per_dataset"] == 1
    assert payload["dataset_count"] == 1
    assert payload["num_prompts"] == COUNTS[dataset]
    assert payload["batch_size"] == batch
    assert payload["mode"] == MODES[mode]
    assert payload["corpus_tokens"] == (65536 if mode == "s" else 0)
    assert payload["num_speculative_tokens"] == 15
    assert payload["max_tokens"] == 384
    assert payload["max_model_len"] == 3072
    result = payload["results"][dataset]
    assert len(result["ids"]) == len(set(result["ids"])) == COUNTS[dataset]
    assert [wave["wave"] for wave in result["waves"]] == ["cold"]
    return payload


def metrics(payload, dataset):
    wave = payload["results"][dataset]["waves"][0]
    stats = wave["spec_metrics"]
    drafts = stats["vllm:spec_decode_num_drafts"]
    accepted = stats["vllm:spec_decode_num_accepted_tokens"]
    return {
        "tps": wave["output_tokens_per_second"],
        "al": accepted / drafts if drafts else None,
        "tokens": wave["output_tokens"],
        "seconds": wave["seconds"],
    }


lines = [
    "# Full-dataset no-seed Qwen N/L/S performance",
    "",
    "Each of the 21 Blazedit, 70 Coding, and 63 RAG prompts is executed once in original dataset order. No request or engine seed is set, and no dataset shuffle, warmup wave, or repeated hot wave is used. Model loading is excluded; first-request runtime work is included. N is native DFlash, L is request-local splice, and S is full splice.",
    "",
    "| Batch | Dataset | Requests | N tok/s | L tok/s | S tok/s | L/N | S/L | S/N | N AL | L AL | S AL |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
script_hashes = set()
dependency_hashes = set()
for batch in (4, 8, 16):
    for dataset, count in COUNTS.items():
        payloads = {mode: load(batch, dataset, mode) for mode in MODES}
        results = [payload["results"][dataset] for payload in payloads.values()]
        assert len({tuple(result["ids"]) for result in results}) == 1
        assert len({result["prompt_sha256"] for result in results}) == 1
        assert len({result["dataset_sha256"] for result in results}) == 1
        assert len({payload["code_path"] for payload in payloads.values()}) == 1
        assert len({payload["target_config_sha256"] for payload in payloads.values()}) == 1
        assert len({payload["draft_config_sha256"] for payload in payloads.values()}) == 1
        script_hashes.update(payload["script_sha256"] for payload in payloads.values())
        dependency_hashes.update(payload["dependency_manifest_sha256"] for payload in payloads.values())
        values = {mode: metrics(payload, dataset) for mode, payload in payloads.items()}
        gains = {
            "L/N": values["l"]["tps"] / values["n"]["tps"] - 1,
            "S/L": values["s"]["tps"] / values["l"]["tps"] - 1,
            "S/N": values["s"]["tps"] / values["n"]["tps"] - 1,
        }
        lines.append(
            f"| B{batch} | {dataset} | {count} | "
            + " | ".join(f"{values[mode]['tps']:.2f}" for mode in MODES)
            + " | "
            + " | ".join(f"{100 * gains[key]:+.2f}%" for key in ("L/N", "S/L", "S/N"))
            + " | "
            + " | ".join(f"{values[mode]['al']:.3f}" for mode in MODES)
            + " |"
        )
assert len(script_hashes) == 1
assert len(dependency_hashes) == 1
lines.extend(
    [
        "",
        "## Run identity",
        "",
        f"- Code: `{CODE}`",
        f"- Run ID: `{RUN_ID}`",
        f"- Device: `{DEVICE}`",
        f"- Script SHA-256: `{script_hashes.pop()}`",
        f"- Dependency manifest SHA-256: `{dependency_hashes.pop()}`",
        f"- Total unique prompts: {sum(COUNTS.values())}",
        "",
    ]
)
content = "\n".join(lines)
print(content, end="")
(ROOT / "REPORT_INPUTS.json").write_text(
    json.dumps(
        {
            "code_sha": CODE,
            "run_id": RUN_ID,
            "device": DEVICE,
            "counts": COUNTS,
            "result_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(ROOT.glob("b*.json"))
            },
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
