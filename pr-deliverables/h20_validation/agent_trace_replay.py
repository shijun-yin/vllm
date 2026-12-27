import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from vllm import LLM, SamplingParams

ROOT = Path("/root/qwen35-9b-deploy")
TRACE = ROOT / "data/swe-smith-tool-00000.parquet"
TARGET = ROOT / "models/Qwen3-4B-FP8"
DRAFT = ROOT / "models/Qwen3-4B-DFlash-b16"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_content(content):
    if isinstance(content, str):
        return content
    return "\n".join(item.get("text", "") for item in content if item["type"] == "text")


def load_turns(tokenizer):
    import pyarrow.parquet as pq

    row = pq.read_table(TRACE, columns=["messages", "instance_id", "traj_id"]).slice(0, 1).to_pylist()[0]
    original = json.loads(row["messages"])
    messages = []
    for message in original:
        normalized = {"role": message["role"], "content": text_content(message["content"])}
        if message.get("tool_calls"):
            normalized["tool_calls"] = message["tool_calls"]
        messages.append(normalized)
    turns = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        history = messages[:index]
        prompt = tokenizer.apply_chat_template(
            history,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_tokens = len(tokenizer(prompt, add_special_tokens=False).input_ids)
        turns.append(
            {
                "turn": len(turns),
                "message_index": index,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_tokens": prompt_tokens,
            }
        )
    return row, turns


def metric_values(llm):
    names = {
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
    }
    return {metric.name: int(metric.value) for metric in llm.get_metrics() if metric.name in names}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["n", "l", "s"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(str(TARGET))
    row, turns = load_turns(tokenizer)
    print(f"TRACE {row['instance_id']} {row['traj_id']} TURNS {len(turns)}")
    print("PROMPT_TOKENS", [turn["prompt_tokens"] for turn in turns])
    if args.prepare_only:
        return
    max_model_len = max(turn["prompt_tokens"] for turn in turns) + 384
    spec = {
        "method": "dflash",
        "model": str(DRAFT),
        "num_speculative_tokens": 15,
        "suffix_decoding_max_tree_depth": 24,
        "suffix_decoding_corpus_tokens": 65536 if args.mode == "s" else 0,
    }
    if args.mode != "n":
        spec.update(suffix_hybrid_mode="splice", suffix_hybrid_prefix_length=1)
    llm = LLM(
        model=str(TARGET),
        language_model_only=True,
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.98,
        enable_prefix_caching=True,
        disable_log_stats=False,
        speculative_config=spec,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "complete": False,
        "dataset": "SWE-bench/SWE-smith-trajectories",
        "dataset_split": "tool",
        "dataset_shard": "data/tool-00000-of-00008.parquet",
        "dataset_sha256": file_sha256(TRACE),
        "instance_id": row["instance_id"],
        "traj_id": row["traj_id"],
        "source_model": "SWE-agent trajectories; current responses regenerated locally",
        "history_policy": "original assistant/tool history; generated current-turn responses are not fed back into prompts",
        "model": str(TARGET),
        "draft_model": str(DRAFT),
        "mode": args.mode,
        "speculative_config": spec,
        "no_seed": True,
        "shuffle": False,
        "prefix_caching": True,
        "max_model_len": max_model_len,
        "max_output_tokens": 384,
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": -1,
        "code_sha": subprocess.check_output(["git", "-C", str(ROOT / "vllm-pr-main"), "rev-parse", "HEAD"], text=True).strip(),
        "turns": [],
    }
    for turn in turns:
        before = metric_values(llm)
        start = time.perf_counter()
        request_output = llm.generate(
            turn["prompt"],
            SamplingParams(temperature=0.8, top_p=1.0, top_k=-1, max_tokens=384),
            use_tqdm=False,
        )[0]
        seconds = time.perf_counter() - start
        after = metric_values(llm)
        completion = request_output.outputs[0]
        delta = {name: after.get(name, 0) - before.get(name, 0) for name in after.keys() | before.keys()}
        accepted = delta.get("vllm:spec_decode_num_accepted_tokens", 0)
        drafts = delta.get("vllm:spec_decode_num_drafts", 0)
        record = {
            key: value for key, value in turn.items() if key != "prompt"
        }
        record.update(
            timestamp=datetime.now(timezone.utc).isoformat(),
            seconds=seconds,
            output_tokens=len(completion.token_ids),
            output_tokens_per_second=len(completion.token_ids) / seconds,
            output_sha256=hashlib.sha256(str(completion.token_ids).encode()).hexdigest(),
            output_text=completion.text,
            finish_reason=completion.finish_reason,
            spec_metrics=delta,
            accepted_per_draft=accepted / drafts if drafts else None,
        )
        payload["turns"].append(record)
        output.with_suffix(output.suffix + ".tmp").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        output.with_suffix(output.suffix + ".tmp").replace(output)
        print(
            f"AGENT_TURN mode={args.mode} turn={turn['turn']} prompt={turn['prompt_tokens']} "
            f"output={record['output_tokens']} seconds={seconds:.6f} tps={record['output_tokens_per_second']:.3f} "
            f"AL={record['accepted_per_draft']}",
            flush=True,
        )
    payload["complete"] = True
    payload["total_seconds"] = sum(turn["seconds"] for turn in payload["turns"])
    payload["total_output_tokens"] = sum(turn["output_tokens"] for turn in payload["turns"])
    payload["output_tokens_per_second"] = payload["total_output_tokens"] / payload["total_seconds"]
    output.with_suffix(output.suffix + ".tmp").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    output.with_suffix(output.suffix + ".tmp").replace(output)


if __name__ == "__main__":
    main()
