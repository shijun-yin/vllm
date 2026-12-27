import argparse
import hashlib
import json
import math
from pathlib import Path

REQUIRED_METADATA = (
    "schema_version",
    "complete",
    "run_id",
    "code_sha",
    "code_dirty",
    "code_diff_sha256",
    "code_path",
    "script_sha256",
    "vllm_version",
    "python_version",
    "dependency_manifest_sha256",
    "dependency_manifest",
    "device_name",
    "target_config_sha256",
    "target_index_sha256",
    "draft_config_sha256",
    "draft_index_sha256",
    "family",
    "mode",
    "model",
    "draft_model",
    "temperature",
    "top_p",
    "top_k",
    "ignore_eos",
    "max_tokens",
    "prefix_len",
    "corpus_tokens",
    "num_prompts",
    "prompt_offset",
    "history_offset",
    "seed_base",
    "batch_size",
    "max_model_len",
    "gpu_memory_utilization",
    "num_speculative_tokens",
    "warmup_wave",
    "hot_rounds",
    "measurement_waves_per_dataset",
    "dataset_count",
    "dataset_manifest_sha256",
    "results",
)


def validate_payload(payload, expected=None):
    for key in REQUIRED_METADATA:
        assert key in payload, f"Missing result metadata: {key}"
    assert payload["schema_version"] == 1
    assert payload["complete"] is True
    assert payload["run_id"]
    assert payload["code_sha"]
    for key, value in (expected or {}).items():
        assert payload.get(key) == value, (
            f"Result manifest mismatch for {key}: {payload.get(key)!r} != {value!r}"
        )
    assert payload["device_name"], "Missing device name"
    if payload.get("no_seed"):
        assert payload["seed_base"] is None, "No-seed run contains a seed base"
    assert payload["warmup_wave"] in (None, True, False), "Invalid warmup flag"
    assert payload["hot_rounds"] >= 0
    assert payload["measurement_waves_per_dataset"] == payload["hot_rounds"] + 1
    spec = payload["speculative_config"]
    if payload["mode"] == "no_spec":
        assert spec is None
    else:
        assert isinstance(spec, dict)
        assert spec["num_speculative_tokens"] == payload["num_speculative_tokens"]
        assert spec["suffix_decoding_corpus_tokens"] == payload["corpus_tokens"]
        if payload["mode"] == "splice":
            assert spec.get("suffix_hybrid_mode") == "splice"
            assert spec.get("suffix_hybrid_prefix_length") == payload["prefix_len"]
            assert spec.get("suffix_hybrid_min_match_length", 4) == payload.get(
                "suffix_hybrid_min_match_length", 4
            )
        else:
            assert "suffix_hybrid_mode" not in spec
        if payload["family"] == "dflash":
            assert spec["model"] == payload["draft_model"]
    results = payload["results"]
    assert len(results) == payload["dataset_count"] > 0
    for dataset, result in results.items():
        assert len(result["ids"]) == payload["num_prompts"], dataset
        assert all(count > 0 for count in result["prompt_tokens"]), dataset
        assert len(result["prompt_tokens"]) == payload["num_prompts"], dataset
        assert len(result["prompt_sha256"]) == 64, dataset
        assert len(result["dataset_sha256"]) == 64, dataset
        waves = result["waves"]
        assert len(waves) == payload["measurement_waves_per_dataset"], dataset
        has_history = payload["history_offset"] is not None
        first_wave = "measurement" if has_history else "cold"
        expected_names = [first_wave] + [
            f"hot-{index}" for index in range(1, payload["hot_rounds"] + 1)
        ]
        assert [wave["wave"] for wave in waves] == expected_names, dataset
        history_wave = result["history_wave"]
        if has_history:
            assert len(result["history_ids"]) == payload["num_prompts"], dataset
            assert not set(result["ids"]) & set(result["history_ids"]), dataset
            assert isinstance(history_wave, dict), dataset
            assert history_wave["wave"] == "history", dataset
        else:
            assert history_wave is None, dataset
        previous_end = None
        timed_waves = ([history_wave] if has_history else []) + waves
        for wave in timed_waves:
            start = wave["start_timestamp"]
            end = wave["end_timestamp"]
            seconds = wave["seconds"]
            assert all(math.isfinite(value) for value in (start, end, seconds)), dataset
            assert start < end and seconds > 0, dataset
            if previous_end is not None:
                assert start >= previous_end, dataset
            previous_end = end
            output_tokens = wave["output_tokens"]
            assert output_tokens > 0, dataset
            assert math.isclose(
                output_tokens / seconds,
                wave["output_tokens_per_second"],
                rel_tol=1e-9,
                abs_tol=1e-9,
            ), dataset
            assert len(wave["token_counts"]) == payload["num_prompts"], dataset
            assert all(count >= 0 for count in wave["token_counts"]), dataset
            assert sum(wave["token_counts"]) == output_tokens, dataset
            assert len(wave["token_hashes"]) == payload["num_prompts"], dataset
            assert sum(wave["finish_reasons"].values()) == payload["num_prompts"], (
                dataset
            )
            if payload["mode"] != "no_spec":
                metrics = wave["spec_metrics"]
                drafts = metrics["vllm:spec_decode_num_drafts"]
                draft_tokens = metrics["vllm:spec_decode_num_draft_tokens"]
                accepted = metrics["vllm:spec_decode_num_accepted_tokens"]
                assert all(
                    math.isfinite(value) and value >= 0
                    for value in (drafts, draft_tokens, accepted)
                ), dataset
                assert accepted <= draft_tokens, dataset
                assert draft_tokens <= payload["num_speculative_tokens"] * drafts, (
                    dataset
                )
                if drafts == 0:
                    assert draft_tokens == accepted == 0, dataset
                if draft_tokens == 0:
                    assert accepted == 0, dataset
                if drafts:
                    assert math.isclose(
                        accepted / drafts,
                        wave["accepted_per_draft"],
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    ), dataset
                else:
                    assert wave["accepted_per_draft"] is None, dataset
                if draft_tokens:
                    assert math.isclose(
                        accepted / draft_tokens,
                        wave["draft_token_acceptance"],
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    ), dataset
                else:
                    assert wave["draft_token_acceptance"] is None, dataset
        if payload["mode"] == "splice":
            stats = result["hybrid_stats"]
            for key in (
                "local_suffix_observed",
                "corpus_suffix_observed",
                "local_suffix_accepted",
                "corpus_suffix_accepted",
            ):
                assert key in stats, (dataset, key)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--expected", action="append", default=[])
    args = parser.parse_args()
    expected = {}
    for item in args.expected:
        key, raw_value = item.split("=", 1)
        try:
            expected[key] = json.loads(raw_value)
        except json.JSONDecodeError:
            expected[key] = raw_value
    payload = json.loads(args.path.read_text())
    validate_payload(payload, expected)
    digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
    print(f"RESULT_VALID {args.path} {digest}")


if __name__ == "__main__":
    main()
