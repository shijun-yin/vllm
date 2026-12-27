import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from importlib.metadata import distributions
from itertools import pairwise
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from validate_benchmark_result import validate_payload

import vllm
from vllm import LLM, SamplingParams

ROOT = Path("/root/qwen35-9b-deploy")
DATASETS = (
    "blazedit",
    "speed_coding",
    "speed_rag",
    "speed_writing",
    "spec_rag",
    "spec_summarization",
)


class StageProfiler:
    def __init__(self, record_events=True):
        self.record_events = record_events
        self.events = {}
        self.intervals = {}
        self.programs = Counter()
        self.origin = None

    def clear(self):
        self.events.clear()
        self.intervals.clear()
        self.programs.clear()
        self.origin = None

    def invoke(self, name, fn, programs=0, shape=None):
        start_time = time.perf_counter()
        if self.record_events:
            if self.origin is None:
                self.origin = torch.cuda.Event(enable_timing=True)
                self.origin.record()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        try:
            return fn()
        finally:
            if self.record_events:
                end.record()
                self.events.setdefault(name, []).append((start, end))
            end_time = time.perf_counter()
            self.intervals.setdefault(name, []).append((start_time, end_time, shape))
            self.programs[name] += programs

    def wrap_method(self, obj, attr, name):
        original = getattr(obj, attr)

        def timed(*args, **kwargs):
            return self.invoke(name, lambda: original(*args, **kwargs))

        setattr(obj, attr, timed)

    def wrap_execute_model(self, runner):
        original = runner.execute_model

        def timed(scheduler_output, *args, **kwargs):
            shape = (
                len(scheduler_output.num_scheduled_tokens),
                scheduler_output.total_num_scheduled_tokens,
                len(scheduler_output.finished_req_ids),
            )
            return self.invoke(
                "execute_model",
                lambda: original(scheduler_output, *args, **kwargs),
                shape=shape,
            )

        runner.execute_model = timed

    def wrap_kernel(self, module, attr, name):
        original = getattr(module, attr)
        profiler = self

        class TimedKernel:
            def __getitem__(self, grid):
                launch = original[grid]
                programs = 1
                for size in grid:
                    programs *= size

                def timed(*args, **kwargs):
                    return profiler.invoke(
                        name, lambda: launch(*args, **kwargs), programs=programs
                    )

                return timed

        setattr(module, attr, TimedKernel())

    def install(self, runner):
        from vllm.v1.worker.gpu.spec_decode.hybrid import speculator as hybrid_module
        from vllm.v1.worker.gpu.spec_decode.suffix import speculator as suffix_module

        self.wrap_execute_model(runner)
        if runner.speculator is not None:
            self.wrap_method(runner.speculator, "propose", "native_propose")
        if runner.splice is None:
            return
        self.wrap_method(runner.splice, "prepare_propose", "splice_prepare")
        self.wrap_method(runner.splice, "postprocess", "splice_postprocess")
        self.wrap_method(
            runner.splice,
            "on_requests_finished_with_lengths",
            "splice_finish_host",
        )
        self.wrap_kernel(
            hybrid_module,
            "_hybrid_observe_kernel",
            "observe",
        )
        self.wrap_kernel(
            hybrid_module,
            "_hybrid_route_publish_kernel",
            "route_publish",
        )
        self.wrap_method(suffix_module, "async_tensor_h2d", "ingest_h2d")
        self.wrap_kernel(
            suffix_module,
            "_suffix_local_scan_kernel",
            "local_scan",
        )
        self.wrap_kernel(
            suffix_module,
            "_suffix_finalize_kernel",
            "corpus_finalize",
        )
        self.wrap_kernel(
            suffix_module,
            "_suffix_ingest_kernel",
            "ingest",
        )

    @staticmethod
    def _merge_intervals(intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    @classmethod
    def _overlap(cls, first, second):
        first = cls._merge_intervals(first)
        second = cls._merge_intervals(second)
        overlap = 0.0
        i = j = 0
        while i < len(first) and j < len(second):
            overlap += max(
                0.0, min(first[i][1], second[j][1]) - max(first[i][0], second[j][0])
            )
            if first[i][1] < second[j][1]:
                i += 1
            else:
                j += 1
        return overlap

    def snapshot(self):
        if self.record_events:
            torch.cuda.synchronize()
        relative = {}
        if self.origin is not None:
            for name, events in self.events.items():
                relative[name] = self._merge_intervals(
                    [
                        (
                            self.origin.elapsed_time(start),
                            self.origin.elapsed_time(end),
                        )
                        for start, end in events
                    ]
                )
        result = {}
        for name, intervals in self.intervals.items():
            durations = [(end - start) * 1000 for start, end, _ in intervals]
            item = {
                "calls": len(intervals),
                "host_ms": sum(durations),
                "max_host_ms": max(durations),
                "p95_host_ms": sorted(durations)[int(0.95 * (len(durations) - 1))],
                "programs": self.programs[name],
            }
            if self.record_events:
                item["device_ms"] = sum(
                    start.elapsed_time(end) for start, end in self.events[name]
                )
                overlaps = {}
                for other, other_intervals in relative.items():
                    if other == name:
                        continue
                    overlap = self._overlap(relative[name], other_intervals)
                    if overlap > 0:
                        overlaps[other] = overlap
                item["overlap_ms"] = overlaps
            if name == "execute_model":
                gaps = [
                    max(0.0, current[0] - previous[1]) * 1000
                    for previous, current in pairwise(intervals)
                ]
                item["gap_host_ms"] = sum(gaps)
                item["max_gap_ms"] = max(gaps, default=0.0)
                item["shape_counts"] = dict(
                    Counter(str(shape) for _, _, shape in intervals)
                )
                item["slowest"] = [
                    {
                        "call": index,
                        "host_ms": durations[index],
                        "gap_before_ms": gaps[index - 1] if index else 0.0,
                        "shape": shape,
                    }
                    for index, (_, _, shape) in sorted(
                        enumerate(intervals), key=lambda pair: durations[pair[0]]
                    )[-5:]
                ]
            result[name] = item
        self.clear()
        return result


class SuffixQualityProfiler:
    def __init__(self, runner, record_trace=False):
        self.runner = runner
        self.splice = runner.splice
        self.record_trace = record_trace
        self.trace = []
        self.trace_wave = None
        self.proposal_seq = 0
        self.pending = {}
        self.cohorts = defaultdict(Counter)
        original_publish = self.splice._publish
        original_prepare = self.splice.prepare_propose
        original_add = self.splice.add_request

        def add_request(req_index, new_req_data):
            self.pending.pop(req_index, None)
            return original_add(req_index, new_req_data)

        def publish(input_batch, model_drafts, suffix_drafts, num_sampled, k):
            drafts = original_publish(
                input_batch, model_drafts, suffix_drafts, num_sampled, k
            )
            prefix_len = self.splice.prefix_len
            for row, req_index in enumerate(input_batch.idx_mapping.tolist()):
                if req_index < 0 or k <= prefix_len:
                    continue
                native = model_drafts[row, :k].cpu().tolist()
                suffix = native[:prefix_len] + suffix_drafts[row].cpu().tolist()
                if (
                    len(suffix) != k
                    or native == suffix
                    or bool(self.splice.structured_output_mask[row].item())
                    or int(self.splice.suffix.num_valid[row].item()) < k - prefix_len
                    or int(self.splice.suffix.match_lens[row].item())
                    < self.splice.min_match
                    or int(num_sampled[row].item()) <= 0
                    or any(token < 0 for token in native[:prefix_len])
                ):
                    continue
                req_states = self.runner.req_states
                self.pending[req_index] = {
                    "req_id": req_states.index_to_req_id[req_index],
                    "length": int(req_states.total_len.gpu[req_index].item()),
                    "native": native,
                    "suffix": suffix,
                    "replaced": bool(self.splice.last_use_suffix[req_index].item()),
                    "match_depth": int(self.splice.suffix.match_lens[row].item()),
                    "prefix_len": prefix_len,
                }
                trial = self.pending[req_index]
                if self.record_trace:
                    self._add_trace_metadata(trial, input_batch, row, req_index, k)
                divergence = next(
                    index
                    for index, (left, right) in enumerate(
                        zip(native, suffix, strict=True)
                    )
                    if left != right
                )
                trial["divergence"] = divergence
                cohort = self.cohorts[f"{trial['match_depth']}/{divergence + 1}"]
                cohort["candidates"] += 1
                cohort["replacements"] += int(trial["replaced"])
            return drafts

        def prepare_propose(input_batch, num_sampled, num_rejected):
            for row, req_index in enumerate(input_batch.idx_mapping.tolist()):
                trial = self.pending.pop(req_index, None)
                if trial is None:
                    continue
                cohort = self.cohorts[
                    f"{trial['match_depth']}/{trial['divergence'] + 1}"
                ]
                count = int(num_sampled[row].item())
                accepted = count - 1
                width = len(trial["native"])
                verified = accepted + int(num_rejected[row].item())
                req_states = self.runner.req_states
                if (
                    trial["req_id"] != req_states.index_to_req_id[req_index]
                    or int(req_states.total_len.gpu[req_index].item())
                    != trial["length"] + count
                    or not 0 <= accepted <= width
                    or verified != width
                ):
                    cohort["censored"] += 1
                    self._record_trace(trial, False, reason="alignment")
                    continue
                sampled = (
                    req_states.all_token_ids.gpu[
                        req_index, trial["length"] : trial["length"] + count
                    ]
                    .cpu()
                    .tolist()
                )
                served = trial["suffix"] if trial["replaced"] else trial["native"]
                other = trial["native"] if trial["replaced"] else trial["suffix"]
                if sampled[:-1] != served[:accepted] or (
                    accepted < width and sampled[-1] == served[accepted]
                ):
                    cohort["censored"] += 1
                    self._record_trace(trial, False, reason="token_mismatch")
                    continue
                divergence = trial["divergence"]
                if accepted < divergence:
                    low = high = 0
                elif accepted > divergence:
                    low = high = accepted - divergence
                elif sampled[-1] == other[divergence]:
                    low, high = accepted - width, -1
                else:
                    low = high = 0
                if not trial["replaced"]:
                    low, high = -high, -low
                cohort["verified"] += 1
                cohort["delta_low"] += low
                cohort["delta_high"] += high
                if trial["replaced"]:
                    cohort["accepted_tail_tokens"] += max(
                        0, accepted - trial["prefix_len"]
                    )
                self._record_trace(
                    trial,
                    True,
                    accepted=accepted,
                    accepted_tail=max(0, accepted - trial["prefix_len"]),
                    prefix_accepted=accepted >= trial["prefix_len"],
                    num_sampled=count,
                    num_rejected=int(num_rejected[row].item()),
                    delta_low=low,
                    delta_high=high,
                )
            return original_prepare(input_batch, num_sampled, num_rejected)

        self.splice.add_request = add_request
        self.splice._publish = publish
        self.splice.prepare_propose = prepare_propose

    def _add_trace_metadata(self, trial, input_batch, row, req_index, k):
        bucket = int(self.splice.last_buckets[req_index].item())
        if bucket < 0:
            raise RuntimeError("A trace candidate must have a valid feedback bucket")
        prefix_len = trial["prefix_len"]
        model = self.splice.model_stats[bucket, :k].float().cpu()
        suffix = self.splice.suffix_stats[bucket, :k].float().cpu()
        model_prob = (model[:, 0] + 1) / (model[:, 1] + 2)
        suffix_prob = (suffix[:, 0] + 1) / (suffix[:, 1] + 2)
        model_survival = torch.cumprod(model_prob, dim=0)
        positions = torch.arange(k)
        suffix_survival = model_survival[prefix_len - 1] * torch.cumprod(
            torch.where(positions < prefix_len, 1.0, suffix_prob), dim=0
        )
        splice_survival = torch.where(
            positions < prefix_len, model_survival, suffix_survival
        )
        source = int(self.splice.suffix.sources[row].item())
        trial.update(
            sequence=self.proposal_seq,
            wave=self.trace_wave,
            width=k,
            req_slot=req_index,
            source=source,
            bucket=bucket,
            route_index=self.splice.num_steps,
            active_decode_rows=sum(
                not bool(value)
                for value in input_batch.is_prefilling_np[: input_batch.num_reqs]
            ),
            native_expected=float(model_survival.sum().item()),
            splice_expected=float(splice_survival.sum().item()),
            history_observed=int(suffix[prefix_len, 1].item()),
            model_observed=int(model[prefix_len, 1].item()),
        )
        self.proposal_seq += 1

    def _record_trace(self, trial, verified, **outcome):
        if not self.record_trace:
            return
        trial.pop("native")
        trial.pop("suffix")
        trial.update(verified=verified, **outcome)
        self.trace.append(trial)

    def reset(self):
        self.pending.clear()
        self.cohorts.clear()
        self.trace.clear()
        self.proposal_seq = 0

    def snapshot(self):
        cohorts = {key: dict(values) for key, values in sorted(self.cohorts.items())}
        totals = Counter()
        for values in self.cohorts.values():
            totals.update(values)
        return {"totals": dict(totals), "cohorts": cohorts}


class SpecStateExtension:
    def reset_spec_state(self):
        speculator = self.model_runner.speculator
        if speculator is not None:
            speculator.reset_state()
        if self.model_runner.splice is not None:
            self.model_runner.splice.reset_state()
        if hasattr(self, "quality_profiler"):
            self.quality_profiler.reset()
        return True

    def enable_quality_profile(self, record_trace=False):
        self.quality_profiler = SuffixQualityProfiler(
            self.model_runner, record_trace=record_trace
        )
        return True

    def set_feedback_trace_wave(self, wave):
        self.quality_profiler.trace_wave = wave
        return True

    def read_feedback_trace(self):
        if not hasattr(self, "quality_profiler"):
            return None
        return self.quality_profiler.trace

    def reset_quality_profile(self):
        if hasattr(self, "quality_profiler"):
            self.quality_profiler.reset()
        return True

    def read_quality_profile(self):
        if not hasattr(self, "quality_profiler"):
            return None
        return self.quality_profiler.snapshot()

    def read_hybrid_stats(self):
        splice = self.model_runner.splice
        if splice is None:
            return None
        corpus_start = splice.suffix_stats.shape[0] // 2
        return {
            "model_accepted": int(splice.model_stats[..., 0].sum().item()),
            "model_observed": int(splice.model_stats[..., 1].sum().item()),
            "suffix_accepted": int(splice.suffix_stats[..., 0].sum().item()),
            "suffix_observed": int(splice.suffix_stats[..., 1].sum().item()),
            "local_suffix_accepted": int(
                splice.suffix_stats[:corpus_start, ..., 0].sum().item()
            ),
            "local_suffix_observed": int(
                splice.suffix_stats[:corpus_start, ..., 1].sum().item()
            ),
            "corpus_suffix_accepted": int(
                splice.suffix_stats[corpus_start:, ..., 0].sum().item()
            ),
            "corpus_suffix_observed": int(
                splice.suffix_stats[corpus_start:, ..., 1].sum().item()
            ),
        }

    def enable_stage_profile(self, record_events=True):
        self.stage_profiler = StageProfiler(record_events=record_events)
        self.stage_profiler.install(self.model_runner)
        return True

    def reset_stage_profile(self):
        if hasattr(self, "stage_profiler"):
            self.stage_profiler.clear()
        return True

    def read_stage_profile(self):
        if not hasattr(self, "stage_profiler"):
            return None
        return self.stage_profiler.snapshot()


def file_sha256(path):
    if path is None or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_file(dataset):
    if dataset == "blazedit":
        return (
            ROOT / "data/blazedit_5k/data/train-00000-of-00001-cd50d93ebdf7cd84.parquet"
        )
    if dataset.startswith("spec_"):
        return ROOT / "data/spec_bench/question.jsonl"
    return ROOT / "data/speed_bench/qualitative/test-00000-of-00001.parquet"


def prompt_sha256(prompts):
    content = [[prompt["id"], prompt["text"]] for prompt in prompts]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def render(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def add_prompt(prompts, tokenizer, request_id, content, max_prompt_tokens):
    text = render(tokenizer, content)
    prompt_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
    if prompt_tokens <= max_prompt_tokens:
        prompts.append({"id": request_id, "text": text, "prompt_tokens": prompt_tokens})


def load_prompts(tokenizer, dataset, count, max_prompt_tokens, offset=0, shuffle=True):
    prompts = []
    if dataset == "blazedit":
        path = (
            ROOT / "data/blazedit_5k/data/train-00000-of-00001-cd50d93ebdf7cd84.parquet"
        )
        rows = list(load_dataset("parquet", data_files=str(path), split="train"))
        if shuffle:
            random.Random(20261122).shuffle(rows)
        for index, row in enumerate(rows):
            if not 0.01 <= float(row["norm_distance"]) <= 0.25:
                continue
            content = (
                "Given a code file, please apply the change requests and generate "
                "the new file.\n\nOriginal file:\n```python\n"
                f"{row['code']}\n```\n\nChange request:\n{row['change_request']}\n\n"
                'Please generate the new code file in the "New file" section below.'
            )
            add_prompt(
                prompts,
                tokenizer,
                f"blazedit-{index}",
                content,
                max_prompt_tokens,
            )
            if len(prompts) == offset + count:
                break
    elif dataset.startswith("spec_"):
        category = dataset.removeprefix("spec_")
        path = ROOT / "data/spec_bench/question.jsonl"
        with path.open() as handle:
            rows = [
                row
                for line in handle
                if line.strip() and (row := json.loads(line))["category"] == category
            ]
        random.Random(20261124).shuffle(rows)
        for row in rows:
            add_prompt(
                prompts,
                tokenizer,
                str(row["question_id"]),
                row["turns"][0],
                max_prompt_tokens,
            )
            if len(prompts) == offset + count:
                break
    else:
        category = dataset.removeprefix("speed_")
        path = ROOT / "data/speed_bench/qualitative/test-00000-of-00001.parquet"
        rows = [
            row
            for row in load_dataset("parquet", data_files=str(path), split="train")
            if row["category"] == category
        ]
        if shuffle:
            random.Random(20261123).shuffle(rows)
        for row in rows:
            if row["turns"][0].startswith("FULL BENCHMARK DATA SHOULD BE FETCHED"):
                continue
            add_prompt(
                prompts,
                tokenizer,
                row["question_id"],
                row["turns"][0],
                max_prompt_tokens,
            )
            if len(prompts) == offset + count:
                break
    if len(prompts) != offset + count:
        raise RuntimeError(
            f"Only {len(prompts)} {dataset} prompts fit the limit at offset {offset}"
        )
    return prompts[offset:]


def metric_values(llm):
    names = {
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
    }
    return {
        metric.name: getattr(metric, "value", 0)
        for metric in llm.get_metrics()
        if metric.name in names
    }


def run_wave(llm, prompts, wave, args):
    sampling_params = [
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=None if args.no_seed else args.seed_base + index,
            max_tokens=args.max_tokens,
            ignore_eos=args.ignore_eos,
        )
        for index in range(len(prompts))
    ]
    before = metric_values(llm)
    if args.profile_stages or args.profile_host:
        llm.collective_rpc("reset_stage_profile")
    if args.quality_profile or args.feedback_trace:
        llm.collective_rpc("reset_quality_profile")
    if args.feedback_trace:
        llm.collective_rpc("set_feedback_trace_wave", kwargs={"wave": wave})
    start_timestamp = time.time()
    start = time.perf_counter()
    outputs = llm.generate(
        [prompt["text"] for prompt in prompts], sampling_params, use_tqdm=False
    )
    seconds = time.perf_counter() - start
    end_timestamp = time.time()
    after = metric_values(llm)
    token_counts = [len(output.outputs[0].token_ids) for output in outputs]
    token_hashes = [
        hashlib.sha256(
            json.dumps(
                list(output.outputs[0].token_ids), separators=(",", ":")
            ).encode()
        ).hexdigest()
        for output in outputs
    ]
    metrics = {
        name: after.get(name, 0) - before.get(name, 0)
        for name in set(before) | set(after)
    }
    drafts = metrics.get("vllm:spec_decode_num_drafts", 0)
    draft_tokens = metrics.get("vllm:spec_decode_num_draft_tokens", 0)
    accepted = metrics.get("vllm:spec_decode_num_accepted_tokens", 0)
    result = {
        "wave": wave,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "seconds": seconds,
        "output_tokens": sum(token_counts),
        "output_tokens_per_second": sum(token_counts) / seconds,
        "token_counts": token_counts,
        "token_hashes": token_hashes,
        "finish_reasons": dict(
            Counter(output.outputs[0].finish_reason for output in outputs)
        ),
        "spec_metrics": metrics,
        "accepted_per_draft": accepted / drafts if drafts else None,
        "draft_token_acceptance": accepted / draft_tokens if draft_tokens else None,
    }
    if args.native_spec_metrics:
        result["request_spec_metrics"] = [
            (
                output.outputs[0].spec_decode_metrics.to_dict()
                if output.outputs[0].spec_decode_metrics is not None
                else None
            )
            for output in outputs
        ]
    if args.profile_stages or args.profile_host:
        result["stage_profile"] = llm.collective_rpc("read_stage_profile")[0]
    if args.quality_profile:
        result["quality_profile"] = llm.collective_rpc("read_quality_profile")[0]
    if args.feedback_trace:
        result["feedback_trace"] = llm.collective_rpc("read_feedback_trace")[0]
    print(
        "WAVE_RESULT="
        + json.dumps(
            {
                key: result[key]
                for key in (
                    "wave",
                    "seconds",
                    "output_tokens",
                    "output_tokens_per_second",
                    "accepted_per_draft",
                )
            }
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["mtp", "dflash"], required=True)
    parser.add_argument("--mode", choices=["no_spec", "pure", "splice"], required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS[:4]))
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--prompt-offset", type=int, default=0)
    parser.add_argument("--history-offset", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hot-rounds", type=int, default=2)
    parser.add_argument("--warmup-wave", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--max-prompt-tokens", type=int, default=2200)
    parser.add_argument("--num-speculative-tokens", type=int)
    parser.add_argument("--prefix-len", type=int, default=1)
    parser.add_argument("--corpus-tokens", type=int, default=65536)
    parser.add_argument("--seed-base", type=int, default=91000)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--quality-profile", action="store_true")
    parser.add_argument("--feedback-trace", action="store_true")
    parser.add_argument("--target-model")
    parser.add_argument("--draft-model")
    parser.add_argument("--target-revision")
    parser.add_argument("--draft-revision")
    parser.add_argument("--max-model-len", type=int, default=3072)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.98)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--profile-host", action="store_true")
    parser.add_argument("--native-spec-metrics", action="store_true")
    parser.add_argument("--native-iteration-details", action="store_true")
    parser.add_argument("--jit-verbose", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.hot_rounds < 0 or args.num_prompts <= 0 or args.max_tokens <= 0:
        parser.error(
            "hot rounds must be nonnegative; prompts and tokens must be positive"
        )
    if (args.quality_profile or args.feedback_trace) and args.mode != "splice":
        parser.error("--quality-profile/--feedback-trace require --mode splice")
    if args.prompt_offset < 0 or (args.history_offset or 0) < 0:
        parser.error("prompt offsets must be non-negative")
    if args.history_offset is not None and args.mode != "splice":
        parser.error("--history-offset requires --mode splice")

    if args.family == "mtp":
        model = (
            Path(args.target_model)
            if args.target_model
            else ROOT / "models/Qwen3.5-9B-AWQ-4bit"
        )
        draft_model = None
        k = args.num_speculative_tokens or 7
    else:
        model = (
            Path(args.target_model)
            if args.target_model
            else ROOT / "models/Qwen3-4B-FP8"
        )
        draft_model = (
            Path(args.draft_model)
            if args.draft_model
            else ROOT / "models/Qwen3-4B-DFlash-b16"
        )
        k = args.num_speculative_tokens or 15

    datasets = args.datasets.split(",")
    if unknown := set(datasets) - set(DATASETS):
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    tokenizer = AutoTokenizer.from_pretrained(str(model), revision=args.target_revision)
    prompts = {
        dataset: load_prompts(
            tokenizer,
            dataset,
            args.num_prompts,
            args.max_prompt_tokens,
            args.prompt_offset,
            shuffle=not args.no_seed,
        )
        for dataset in datasets
    }
    history_prompts = (
        {
            dataset: load_prompts(
                tokenizer,
                dataset,
                args.num_prompts,
                args.max_prompt_tokens,
                args.history_offset,
                shuffle=not args.no_seed,
            )
            for dataset in datasets
        }
        if args.history_offset is not None
        else None
    )
    if args.prepare_only:
        for dataset, items in prompts.items():
            print(
                dataset,
                len(items),
                "tokens",
                min(item["prompt_tokens"] for item in items),
                max(item["prompt_tokens"] for item in items),
                [item["id"] for item in items],
            )
        return

    spec = None
    if args.mode != "no_spec":
        spec = {
            "method": args.family,
            "num_speculative_tokens": k,
            "suffix_decoding_max_tree_depth": 24,
            "suffix_decoding_corpus_tokens": args.corpus_tokens,
        }
        if draft_model is not None:
            spec["model"] = str(draft_model)
        if args.draft_revision is not None:
            spec["revision"] = args.draft_revision
        if args.mode == "splice":
            spec.update(
                suffix_hybrid_mode="splice",
                suffix_hybrid_prefix_length=args.prefix_len,
                suffix_hybrid_min_match_length=4,
            )

    llm = LLM(
        model=str(model),
        revision=args.target_revision,
        language_model_only=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        disable_log_stats=False,
        per_request_spec_decode_metrics=(
            "detailed" if args.native_spec_metrics else "none"
        ),
        enable_logging_iteration_details=args.native_iteration_details,
        jit_monitor_verbose=args.jit_verbose,
        speculative_config=spec,
        worker_extension_cls=f"{__name__}.SpecStateExtension",
        **({} if args.no_seed else {"seed": 1234}),
    )
    if args.profile_stages or args.profile_host:
        llm.collective_rpc(
            "enable_stage_profile",
            kwargs={"record_events": args.profile_stages},
        )
    if args.quality_profile or args.feedback_trace:
        llm.collective_rpc(
            "enable_quality_profile",
            kwargs={"record_trace": args.feedback_trace},
        )
    results = {}
    for dataset in datasets:
        llm.collective_rpc("reset_spec_state")
        if args.warmup_wave:
            run_wave(llm, prompts[dataset], "warmup", args)
            llm.collective_rpc("reset_spec_state")
        history_wave = None
        if history_prompts is not None:
            history_wave = run_wave(llm, history_prompts[dataset], "history", args)
        waves = [
            run_wave(
                llm,
                prompts[dataset],
                "measurement" if history_wave is not None else "cold",
                args,
            )
        ]
        waves.extend(
            run_wave(llm, prompts[dataset], f"hot-{index + 1}", args)
            for index in range(args.hot_rounds)
        )
        results[dataset] = {
            "ids": [prompt["id"] for prompt in prompts[dataset]],
            "prompt_tokens": [prompt["prompt_tokens"] for prompt in prompts[dataset]],
            "prompt_sha256": prompt_sha256(prompts[dataset]),
            "dataset_sha256": file_sha256(dataset_file(dataset)),
            "history_ids": (
                [prompt["id"] for prompt in history_prompts[dataset]]
                if history_prompts is not None
                else None
            ),
            "history_prompt_tokens": (
                [prompt["prompt_tokens"] for prompt in history_prompts[dataset]]
                if history_prompts is not None
                else None
            ),
            "history_prompt_sha256": (
                prompt_sha256(history_prompts[dataset])
                if history_prompts is not None
                else None
            ),
            "history_wave": history_wave,
            "waves": waves,
            "hybrid_stats": llm.collective_rpc("read_hybrid_stats")[0],
        }
    dependency_manifest = json.dumps(
        {
            distribution.metadata["Name"].lower(): distribution.version
            for distribution in distributions()
        },
        sort_keys=True,
    )
    try:
        source = ROOT / "vllm-pr-main"
        code_sha = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        code_diff = subprocess.check_output(["git", "-C", str(source), "diff"])
        code_status = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        code_sha = None
        code_diff = b""
        code_status = ""
    output = {
        "schema_version": 1,
        "complete": True,
        "run_id": os.environ.get("BENCH_RUN_ID", f"manual-{time.time_ns()}"),
        "script_sha256": file_sha256(__file__),
        "vllm_version": vllm.__version__,
        "python_version": sys.version,
        "dependency_manifest_sha256": hashlib.sha256(
            dependency_manifest.encode()
        ).hexdigest(),
        "dependency_manifest": dependency_manifest,
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
        "target_config_sha256": file_sha256(model / "config.json"),
        "target_index_sha256": file_sha256(model / "model.safetensors.index.json"),
        "draft_config_sha256": (
            file_sha256(draft_model / "config.json")
            if draft_model is not None
            else None
        ),
        "draft_index_sha256": (
            file_sha256(draft_model / "model.safetensors.index.json")
            if draft_model is not None
            else None
        ),
        "code_sha": code_sha,
        "code_dirty": bool(code_status),
        "code_diff_sha256": hashlib.sha256(code_diff).hexdigest(),
        "code_path": vllm.__file__,
        "speculative_config": spec,
        "family": args.family,
        "mode": args.mode,
        "model": str(model),
        "target_revision": args.target_revision,
        "draft_revision": args.draft_revision,
        "draft_model": (
            str(draft_model)
            if draft_model is not None and args.mode != "no_spec"
            else None
        ),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "ignore_eos": args.ignore_eos,
        "max_tokens": args.max_tokens,
        "prefix_len": args.prefix_len,
        "corpus_tokens": args.corpus_tokens,
        "num_prompts": args.num_prompts,
        "prompt_offset": args.prompt_offset,
        "history_offset": args.history_offset,
        "seed_base": None if args.no_seed else args.seed_base,
        "no_seed": args.no_seed,
        "quality_profile": args.quality_profile or None,
        "feedback_trace": args.feedback_trace or None,
        "batch_size": args.batch_size,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "num_speculative_tokens": k if args.mode != "no_spec" else 0,
        "profile_stages": args.profile_stages,
        "profile_host": args.profile_host or None,
        "native_spec_metrics": args.native_spec_metrics or None,
        "native_iteration_details": args.native_iteration_details or None,
        "jit_verbose": args.jit_verbose or None,
        "warmup_wave": bool(args.warmup_wave),
        "hot_rounds": args.hot_rounds,
        "measurement_waves_per_dataset": 1 + args.hot_rounds,
        "dataset_count": len(results),
        "dataset_manifest_sha256": hashlib.sha256(
            json.dumps(
                {dataset: file_sha256(dataset_file(dataset)) for dataset in datasets},
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "wsl_pin_memory": os.environ.get("VLLM_WSL2_ENABLE_PIN_MEMORY"),
        "results": results,
    }
    validate_payload(output)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(json.dumps(output, indent=2))
    validate_payload(json.loads(temporary_path.read_text()))
    temporary_path.replace(output_path)
    print("UPSTREAM_BENCH_RESULT=" + json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
