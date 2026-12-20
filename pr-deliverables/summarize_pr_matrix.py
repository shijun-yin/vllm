import json
import os
import statistics
from pathlib import Path

ROOT = Path(
    os.environ.get("PR_PERF_ROOT", "/root/qwen35-9b-deploy/results/pr-performance")
)
SEEDS = {
    4: [91000, 191000, 291000, 391000],
    8: [91000, 291000],
    16: [91000, 291000],
}


def hot_metrics(result):
    waves = [wave for wave in result["waves"] if wave["wave"].startswith("hot-")]
    seconds = sum(wave["seconds"] for wave in waves)
    output_tokens = sum(wave["output_tokens"] for wave in waves)
    accepted = sum(
        wave["spec_metrics"].get("vllm:spec_decode_num_accepted_tokens", 0)
        for wave in waves
    )
    drafts = sum(
        wave["spec_metrics"].get("vllm:spec_decode_num_drafts", 0) for wave in waves
    )
    return output_tokens / seconds, accepted / drafts if drafts else None


rows = []
for batch, seeds in SEEDS.items():
    for seed in seeds:
        pure_path = ROOT / f"b{batch}_s{seed}_pure.json"
        splice_path = ROOT / f"b{batch}_s{seed}_splice.json"
        pure = json.loads(pure_path.read_text())
        splice = json.loads(splice_path.read_text())
        for name in pure["results"]:
            pure_result = pure["results"][name]
            splice_result = splice["results"][name]
            assert pure_result["ids"] == splice_result["ids"]
            assert pure_result["prompt_tokens"] == splice_result["prompt_tokens"]
            pure_tps, pure_al = hot_metrics(pure_result)
            splice_tps, splice_al = hot_metrics(splice_result)
            stats = splice_result["hybrid_stats"]
            observed = stats["suffix_observed"] if stats else 0
            assert observed > 0
            rows.append(
                {
                    "batch": batch,
                    "seed": seed,
                    "dataset": name,
                    "pure_tps": pure_tps,
                    "splice_tps": splice_tps,
                    "delta": splice_tps / pure_tps - 1,
                    "pure_al": pure_al,
                    "splice_al": splice_al,
                    "observed": observed,
                }
            )

print("## Aggregate")
print("| Batch | Dataset | Seeds | Pure tok/s | Splice tok/s | Mean delta | Delta range |")
print("|---:|---|---:|---:|---:|---:|---:|")
for batch, seeds in SEEDS.items():
    for name in dict.fromkeys(row["dataset"] for row in rows):
        group = [
            row for row in rows if row["batch"] == batch and row["dataset"] == name
        ]
        assert len(group) == len(seeds)
        print(
            f"| B{batch} | {name} | {len(group)} | "
            f"{statistics.mean(row['pure_tps'] for row in group):.2f} | "
            f"{statistics.mean(row['splice_tps'] for row in group):.2f} | "
            f"{statistics.mean(row['delta'] for row in group):+.2%} | "
            f"{min(row['delta'] for row in group):+.2%} .. "
            f"{max(row['delta'] for row in group):+.2%} |"
        )

print("\n## Per-seed")
print(
    "| Batch | Seed | Dataset | Pure tok/s | Splice tok/s | Delta | "
    "Pure AL | Splice AL | Suffix observed |"
)
print("|---:|---:|---|---:|---:|---:|---:|---:|---:|")
for row in rows:
    print(
        f"| B{row['batch']} | {row['seed']} | {row['dataset']} | "
        f"{row['pure_tps']:.2f} | {row['splice_tps']:.2f} | "
        f"{row['delta']:+.2%} | {row['pure_al']:.3f} | "
        f"{row['splice_al']:.3f} | {row['observed']} |"
    )
