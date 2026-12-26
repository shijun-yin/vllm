import json
import os
import statistics
from pathlib import Path

from h20_validation.validate_benchmark_result import validate_payload

EXPECTED_CODE_SHA = os.environ.get(
    "NLS_CODE_SHA", "80c92491a3cfc121f45af43e19f69969248a1fa2"
)
EXPECTED_RUN_ID = os.environ.get("NLS_RUN_ID", "nls-py314-80c")
EXPECTED_DEVICE_NAME = os.environ.get(
    "NLS_DEVICE_NAME", "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
)
ROOT = Path(
    os.environ.get("NLS_ROOT", "/root/qwen35-9b-deploy/results/pr-performance-nls-80c")
)
SEEDS = {
    4: [91000, 191000, 291000, 391000],
    8: [91000, 291000],
    16: [91000, 291000],
}
MODES = ["n", "l", "s"]


def load(batch, seed, mode):
    path = ROOT / f"b{batch}_s{seed}_{mode}.json"
    payload = json.loads(path.read_text())
    validate_payload(payload)
    assert payload["code_sha"] == EXPECTED_CODE_SHA
    assert payload["run_id"] == EXPECTED_RUN_ID
    assert payload["code_dirty"] is False
    assert payload["batch_size"] == batch
    assert payload["seed_base"] == seed
    assert payload["mode"] == ("pure" if mode == "n" else "splice")
    assert payload["corpus_tokens"] == (65536 if mode == "s" else 0)
    assert payload["temperature"] == 0.8
    assert payload["top_p"] == 1.0
    assert payload["top_k"] == -1
    assert payload["max_tokens"] == 384
    assert payload["num_prompts"] == 16
    assert payload["prefix_len"] == 1
    assert payload["num_speculative_tokens"] == 15
    assert payload["hot_rounds"] == 2
    assert payload["warmup_wave"] is True
    assert payload["device_name"] == EXPECTED_DEVICE_NAME
    return payload


def metrics(result, hot):
    waves = [wave for wave in result["waves"] if wave["wave"].startswith("hot-") == hot]
    assert len(waves) == (2 if hot else 1)
    seconds = sum(wave["seconds"] for wave in waves)
    output_tokens = sum(wave["output_tokens"] for wave in waves)
    drafts = sum(
        wave["spec_metrics"].get("vllm:spec_decode_num_drafts", 0) for wave in waves
    )
    accepted = sum(
        wave["spec_metrics"].get("vllm:spec_decode_num_accepted_tokens", 0)
        for wave in waves
    )
    return {
        "tps": output_tokens / seconds,
        "al": accepted / drafts if drafts else None,
        "seconds": seconds,
        "output_tokens": output_tokens,
    }


rows = []
versions = set()
for batch, seeds in SEEDS.items():
    for seed in seeds:
        runs = {mode: load(batch, seed, mode) for mode in MODES}
        identity = {
            (
                run["run_id"],
                run["code_sha"],
                run["script_sha256"],
                run["target_config_sha256"],
                run["draft_config_sha256"],
                run["dataset_manifest_sha256"],
                run["python_version"],
                run["dependency_manifest_sha256"],
                run["device_name"],
                run["warmup_wave"],
            )
            for run in runs.values()
        }
        assert len(identity) == 1
        versions.add((runs["n"]["run_id"], runs["n"]["code_sha"]))
        for dataset in runs["n"]["results"]:
            results = {mode: runs[mode]["results"][dataset] for mode in MODES}
            assert len({tuple(result["ids"]) for result in results.values()}) == 1
            assert len({result["prompt_sha256"] for result in results.values()}) == 1
            for hot in (False, True):
                values = {
                    mode: metrics(result, hot) for mode, result in results.items()
                }
                rows.append(
                    {
                        "batch": batch,
                        "seed": seed,
                        "dataset": dataset,
                        "hot": hot,
                        **{
                            f"{mode}_{key}": value[key]
                            for mode, value in values.items()
                            for key in ("tps", "al", "seconds", "output_tokens")
                        },
                        "ln": values["l"]["tps"] / values["n"]["tps"] - 1,
                        "sl": values["s"]["tps"] / values["l"]["tps"] - 1,
                        "sn": values["s"]["tps"] / values["n"]["tps"] - 1,
                    }
                )

assert len(rows) == 48
print("# Same-round N/L/S performance")
print()
print(
    "N: native DFlash; L: request-local splice; S: full splice. Each batch/seed unit ran all three modes adjacently with order rotation and identical manifests."
)
print()
for hot in (False, True):
    title = "Hot (two combined waves)" if hot else "Cold"
    print(f"## {title}")
    print()
    print("| Batch | Dataset | Seeds | L/N | S/L | S/N | Negative L/N | Negative S/L |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for batch, seeds in SEEDS.items():
        for dataset in ("blazedit", "speed_coding", "speed_rag"):
            group = [
                row
                for row in rows
                if row["hot"] == hot
                and row["batch"] == batch
                and row["dataset"] == dataset
            ]
            assert len(group) == len(seeds)
            print(
                f"| B{batch} | {dataset} | {len(group)} | "
                f"{statistics.mean(row['ln'] for row in group):+.2%} | "
                f"{statistics.mean(row['sl'] for row in group):+.2%} | "
                f"{statistics.mean(row['sn'] for row in group):+.2%} | "
                f"{sum(row['ln'] < 0 for row in group)}/{len(group)} | "
                f"{sum(row['sl'] < 0 for row in group)}/{len(group)} |"
            )
    print()

print("## Per-seed hot results")
print()
print(
    "| Batch | Seed | Dataset | N tok/s | L tok/s | S tok/s | L/N | S/L | S/N | N AL | L AL | S AL |"
)
print("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in (row for row in rows if row["hot"]):
    print(
        f"| B{row['batch']} | {row['seed']} | {row['dataset']} | "
        f"{row['n_tps']:.2f} | {row['l_tps']:.2f} | {row['s_tps']:.2f} | "
        f"{row['ln']:+.2%} | {row['sl']:+.2%} | {row['sn']:+.2%} | "
        f"{row['n_al']:.3f} | {row['l_al']:.3f} | {row['s_al']:.3f} |"
    )
print()
print("## Pair outcomes")
print()
print("Outcomes use unrounded per-pair ratios; ties are not positive gains.")
print()
print(
    "| Wave | Pairs | Positive L/N | Positive S/L | Positive S/N | Positive mean S/N groups |"
)
print("|---|---:|---:|---:|---:|---:|")
for hot in (False, True):
    group = [row for row in rows if row["hot"] == hot]
    assert len(group) == 24
    positive = {
        mode: sum(row[mode] > 0 for row in group) for mode in ("ln", "sl", "sn")
    }
    mean_groups = 0
    for batch, seeds in SEEDS.items():
        for dataset in ("blazedit", "speed_coding", "speed_rag"):
            cells = [
                row
                for row in group
                if row["batch"] == batch and row["dataset"] == dataset
            ]
            assert len(cells) == len(seeds)
            mean_groups += statistics.mean(row["sn"] for row in cells) > 0
    print(
        f"| {'Hot' if hot else 'Cold'} | {len(group)} | "
        f"{positive['ln']} | {positive['sl']} | {positive['sn']} | {mean_groups}/9 |"
    )
print()

print("## Run identities")
print()
for run_id, code_sha in sorted(versions):
    print(f"- `{run_id}`: `{code_sha}`")
