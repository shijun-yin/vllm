# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import json
import math
import weakref
from collections import Counter, defaultdict
from statistics import median
from typing import TYPE_CHECKING, Any

import pytest
import regex as re
from scipy.stats import chi2_contingency

import vllm.envs as envs
from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.platforms import current_platform
from vllm.sampling_params import StructuredOutputsParams

from .utils import compute_acceptance_rate

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def check_structured_output_preserves_sampling_distribution(
    vllm_runner,
    spec_config,
    async_scheduling,
    model="Qwen/Qwen3-4B",
    num_samples=4000,
    check_target_logprobs=False,
    **runner_kwargs,
):
    regex = r'\{"city": "(Paris|Berlin|Madrid)"\}'
    cities_counts = []
    for config in (None, spec_config):
        with vllm_runner(
            model,
            speculative_config=config,
            async_scheduling=async_scheduling,
            enforce_eager=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.8,
            disable_log_stats=False,
            **runner_kwargs,
        ) as runner:
            params = [
                SamplingParams(
                    temperature=1.0,
                    max_tokens=32,
                    seed=i,
                    logprobs=0 if check_target_logprobs else None,
                    structured_outputs=StructuredOutputsParams(regex=regex),
                )
                for i in range(num_samples)
            ]
            outputs = runner.get_llm().chat(
                [[{"role": "user", "content": "Name a random European capital."}]]
                * num_samples,
                params,
                use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            if config is not None:
                assert compute_acceptance_rate(runner.get_llm().get_metrics()) > 0
            texts = [o.outputs[0].text for o in outputs]
            assert all(re.fullmatch(regex, text) for text in texts), (
                "Grammar-invalid output"
            )
            if check_target_logprobs:
                for output in outputs:
                    completion = output.outputs[0]
                    assert completion.logprobs is not None
                    for token_id, logprobs in zip(
                        completion.token_ids, completion.logprobs, strict=True
                    ):
                        assert token_id in logprobs
                        assert math.isfinite(logprobs[token_id].logprob)
            cities_counts.append(Counter(texts))
    assert_grammar_distribution_unchanged(*cities_counts)


@pytest.mark.parametrize("rejection_sample_method", ["standard", "block"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@single_gpu_only
def test_structured_output_preserves_sampling_distribution(
    rejection_sample_method, async_scheduling, vllm_runner
):
    check_structured_output_preserves_sampling_distribution(
        vllm_runner,
        {
            "method": "dflash",
            "model": "z-lab/Qwen3-4B-DFlash-b16",
            "num_speculative_tokens": 3,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": rejection_sample_method,
        },
        async_scheduling,
    )


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@single_gpu_only
def test_splice_preserves_sampling_distribution(async_scheduling, vllm_runner):
    check_structured_output_preserves_sampling_distribution(
        vllm_runner,
        {
            "method": "dflash",
            "model": "z-lab/Qwen3-4B-DFlash-b16",
            "num_speculative_tokens": 3,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
            "suffix_hybrid_mode": "splice",
            "suffix_hybrid_min_match_length": 2,
            "suffix_decoding_max_tree_depth": 8,
            "suffix_decoding_corpus_tokens": 65536,
        },
        async_scheduling,
        model=("Qwen/Qwen3-4B-FP8" if current_platform.is_cuda() else "Qwen/Qwen3-4B"),
        num_samples=2000,
        check_target_logprobs=True,
        max_model_len=256,
        max_num_seqs=256,
    )


class SpliceSamplingProbe:
    model_runner: "GPUModelRunner"

    def read_splice_state(self):
        splice = self.model_runner.splice
        if splice is None:
            return 0, 0
        corpus_start = splice.suffix_stats.shape[0] // 2
        return (
            int(splice.suffix_stats[..., 1].sum().item()),
            int(splice.suffix_stats[corpus_start:, ..., 1].sum().item()),
        )

    def enable_splice_trace(self):
        splice = self.model_runner.splice
        assert splice is not None
        self.splice_events: list[dict[str, Any]] = []
        self.splice_pending: dict[int, dict[str, Any]] = {}
        self.splice_proposal_seq = 0
        original_postprocess = splice.postprocess
        original_prepare = splice.prepare_propose
        original_add = splice.add_request

        def add_request(req_index, new_req_data):
            self.splice_pending.pop(req_index, None)
            return original_add(req_index, new_req_data)

        def postprocess(model_drafts, input_batch, num_sampled, last_sampled, k):
            drafts = original_postprocess(
                model_drafts, input_batch, num_sampled, last_sampled, k
            )
            if k > 0:
                self.splice_proposal_seq += 1
                req_states = self.model_runner.req_states
                for batch_index, req_index in enumerate(
                    input_batch.idx_mapping.tolist()
                ):
                    if req_index < 0 or not splice.last_use_suffix[req_index].item():
                        continue
                    native_draft = model_drafts[batch_index, :k].cpu().tolist()
                    final_draft = drafts[batch_index, :k].cpu().tolist()
                    first_difference = next(
                        (
                            index
                            for index, (native, final) in enumerate(
                                zip(native_draft, final_draft, strict=True)
                            )
                            if native != final
                        ),
                        k,
                    )
                    if first_difference == k:
                        continue
                    engine_request_id = req_states.index_to_req_id[req_index]
                    self.splice_pending[req_index] = {
                        "request_id": engine_request_id.split("-", 1)[0],
                        "request_lifecycle": engine_request_id,
                        "proposal_seq": self.splice_proposal_seq,
                        "start": int(req_states.total_len.gpu[req_index].item())
                        - int(req_states.prompt_len.np[req_index]),
                        "native_draft": native_draft,
                        "draft": final_draft,
                        "first_difference": first_difference,
                        "prefix_len": splice.prefix_len,
                    }
            return drafts

        def prepare_propose(input_batch, num_sampled, num_rejected):
            for batch_index, req_index in enumerate(input_batch.idx_mapping.tolist()):
                event = self.splice_pending.pop(req_index, None)
                if event is None:
                    continue
                accepted = int(num_sampled[batch_index].item()) - 1
                event["accepted"] = accepted
                event["verified"] = accepted + int(num_rejected[batch_index].item())
                event["rejected"] = bool(num_rejected[batch_index].item())
                self.splice_events.append(event)
            return original_prepare(input_batch, num_sampled, num_rejected)

        splice.add_request = add_request
        splice.postprocess = postprocess
        splice.prepare_propose = prepare_propose
        return True

    def read_splice_trace(self):
        return self.splice_events


def _conditional_tokens(outputs, position, prefix):
    samples = []
    for output in outputs:
        completion = output.outputs[0]
        if (
            len(completion.token_ids) > position
            and tuple(completion.token_ids[:position]) == prefix
        ):
            samples.append(completion.token_ids[position])
    return samples


def _token_logprob(output, position, token):
    completion = output.outputs[0]
    if len(completion.token_ids) <= position:
        return None
    logprobs = completion.logprobs[position]
    return logprobs[token].logprob if token in logprobs else None


def check_splice_affected_positions(
    outputs_by_mode,
    events,
    max_output_tokens=None,
    check_numerical_equivalence=True,
    allow_async_terminal_trim=False,
):
    splice_outputs = {output.request_id: output for output in outputs_by_mode["splice"]}
    other_outputs = {
        mode: {output.request_id: output for output in outputs}
        for mode, outputs in outputs_by_mode.items()
        if mode != "splice"
    }
    affected: dict[str, set[tuple[int, tuple[int, ...]]]] = {
        "accepted": set(),
        "accepted_after": set(),
        "rejected": set(),
        "rejected_after": set(),
    }
    event_logprobs = []
    reached_events = 0
    reached_positions = Counter()
    missing_positions = Counter()
    missing_outputs = []
    event_keys = set()
    lifecycle_outputs = {}
    output_lifecycles = {}
    latest_rounds = {}
    latest_positions = {}
    for event in events:
        for field in (
            "request_lifecycle",
            "proposal_seq",
            "start",
            "native_draft",
            "draft",
            "first_difference",
            "accepted",
            "verified",
            "rejected",
        ):
            assert field in event, f"Missing probe field: {field}"
        event_key = (event["request_lifecycle"], event["proposal_seq"])
        assert event_key not in event_keys, f"Duplicate probe event: {event_key}"
        event_keys.add(event_key)
        draft_offset = event["first_difference"]
        accepted = event["accepted"]
        verified = event["verified"]
        assert 0 <= draft_offset < len(event["draft"])
        assert 0 <= accepted <= verified <= len(event["draft"])
        assert event["rejected"] == (accepted < verified)
        assert event["native_draft"][:draft_offset] == event["draft"][:draft_offset]
        assert event["native_draft"][draft_offset] != event["draft"][draft_offset]
        lifecycle = event["request_lifecycle"]
        request_id = event["request_id"]
        assert lifecycle_outputs.setdefault(lifecycle, request_id) == request_id
        assert output_lifecycles.setdefault(request_id, lifecycle) == lifecycle
        assert event["start"] >= 0
        assert event["proposal_seq"] > latest_rounds.get(lifecycle, -1)
        if lifecycle in latest_positions:
            previous_start, previous_accepted = latest_positions[lifecycle]
            assert event["start"] >= previous_start + previous_accepted + 1
        latest_rounds[lifecycle] = event["proposal_seq"]
        latest_positions[lifecycle] = event["start"], accepted
        if verified <= draft_offset or accepted < draft_offset:
            continue
        positions = []
        if accepted > draft_offset:
            positions.append(("accepted", draft_offset))
            positions.extend(
                ("accepted_after", offset)
                for offset in range(draft_offset + 1, accepted)
            )
        if event["rejected"]:
            kind = "rejected" if accepted == draft_offset else "rejected_after"
            positions.append((kind, accepted))
        if not positions:
            continue
        reached_events += 1
        output = splice_outputs[event["request_id"]]
        token_ids = output.outputs[0].token_ids
        visible_accepted = min(accepted, max(0, len(token_ids) - event["start"]))
        if event["start"] + accepted > len(token_ids):
            finish_reason = output.outputs[0].finish_reason
            valid_terminal_trim = finish_reason == "stop" or (
                finish_reason == "length"
                and max_output_tokens is not None
                and len(token_ids) == max_output_tokens
            )
            fully_trimmed_async_round = (
                allow_async_terminal_trim
                and visible_accepted == 0
                and 0 <= event["start"] - len(token_ids) <= len(event["draft"])
            )
            assert valid_terminal_trim and (
                visible_accepted > 0 or fully_trimmed_async_round
            ), (
                f"Accepted draft extends past output for {event['request_id']}: "
                f"{event['start']} + {accepted} > {len(token_ids)}; "
                f"finish_reason={finish_reason}"
            )
        if (
            output.outputs[0].finish_reason == "length"
            and max_output_tokens is not None
        ):
            assert len(token_ids) == max_output_tokens, (
                f"Length-terminated output has {len(token_ids)} tokens, "
                f"expected {max_output_tokens}"
            )
        for offset in range(visible_accepted):
            position = event["start"] + offset
            assert token_ids[position] == event["draft"][offset], (
                f"Accepted draft mismatch at {position} for {event['request_id']}: "
                f"{token_ids[position]} != {event['draft'][offset]}"
            )
        for kind, draft_offset in positions:
            position = event["start"] + draft_offset
            reached_positions[kind] += 1
            if position >= len(token_ids):
                finish_reason = output.outputs[0].finish_reason
                reason = (
                    finish_reason
                    if finish_reason in ("length", "stop")
                    else "unexpected_missing"
                )
                missing_positions[kind] += 1
                missing_outputs.append(
                    {
                        "request_id": event["request_id"],
                        "request_lifecycle": event["request_lifecycle"],
                        "proposal_seq": event["proposal_seq"],
                        "kind": kind,
                        "start": event["start"],
                        "position": position,
                        "accepted": accepted,
                        "verified": verified,
                        "output_length": len(token_ids),
                        "finish_reason": finish_reason,
                        "max_output_tokens": max_output_tokens,
                        "reason": reason,
                    }
                )
                assert reason != "unexpected_missing", (
                    f"Missing output at {position} for {event['request_id']}: "
                    f"finish_reason={finish_reason}"
                )
                continue
            prefix = tuple(token_ids[:position])
            affected[kind].add((position, prefix))
            sampled_token = token_ids[position]
            event_logprobs.append((kind, event, position, prefix, sampled_token))

    compared = {kind: 0 for kind in affected}
    distribution_groups: list[dict[str, Any]] = []
    grouped_kinds = defaultdict(set)
    for kind, groups in affected.items():
        for group in groups:
            grouped_kinds[group].add(kind)
    for (position, prefix), kinds in sorted(grouped_kinds.items()):
        samples = {
            mode: _conditional_tokens(outputs, position, prefix)
            for mode, outputs in outputs_by_mode.items()
        }
        if not all(len(sample) >= 10 for sample in samples.values()):
            continue
        if check_numerical_equivalence:
            assert_grammar_distribution_unchanged(
                Counter(samples["native"]), Counter(samples["splice"])
            )
            assert_grammar_distribution_unchanged(
                Counter(samples["target"]), Counter(samples["splice"])
            )
        for kind in kinds:
            compared[kind] += 1
        distinct_tokens = {mode: len(set(sample)) for mode, sample in samples.items()}
        degrees_of_freedom = len(set().union(*map(set, samples.values()))) - 1
        distribution_groups.append(
            {
                "kinds": sorted(kinds),
                "position": position,
                "prefix": list(prefix),
                "samples": {mode: len(sample) for mode, sample in samples.items()},
                "distinct_tokens": distinct_tokens,
                "degrees_of_freedom": degrees_of_freedom,
                "check_type": (
                    "deterministic"
                    if degrees_of_freedom == 0
                    else "distribution"
                    if check_numerical_equivalence
                    else "distribution_unchecked"
                ),
                "numerical_equivalence_checked": check_numerical_equivalence,
            }
        )
    assert compared["accepted"] and compared["rejected"], (
        f"Insufficient affected distribution groups: {compared}"
    )

    matched = {(kind, mode): 0 for kind in affected for mode in other_outputs}
    expected = Counter(kind for kind, *_ in event_logprobs)
    logprob_errors = defaultdict(list)
    native_target_errors = defaultdict(list)
    native_baseline_errors = defaultdict(list)
    group_expected = Counter()
    group_matches = defaultdict(Counter)
    for kind, event, position, prefix, candidate in event_logprobs:
        group_key = kind, position, prefix
        group_expected[group_key] += 1
        splice_logprob = _token_logprob(
            splice_outputs[event["request_id"]], position, candidate
        )
        if splice_logprob is None:
            continue
        assert math.isfinite(splice_logprob), (
            f"Non-finite splice logprob at {position}: {splice_logprob}"
        )
        reference_logprobs = {}
        for mode, outputs in other_outputs.items():
            output = outputs[event["request_id"]]
            if tuple(output.outputs[0].token_ids[:position]) != prefix:
                continue
            other_logprob = _token_logprob(output, position, candidate)
            if other_logprob is None:
                continue
            assert math.isfinite(other_logprob), (
                f"Non-finite {mode} logprob at {position}: {other_logprob}"
            )
            reference_logprobs[mode] = other_logprob
            error = abs(splice_logprob - other_logprob)
            assert math.isfinite(error), f"Non-finite logprob error at {position}"
            logprob_errors[kind, mode].append(error)
            matched[kind, mode] += 1
            group_matches[group_key][mode] += 1
        if "native" in reference_logprobs and "target" in reference_logprobs:
            native_target_errors[kind].append(
                abs(reference_logprobs["native"] - reference_logprobs["target"])
            )
        if "native" in reference_logprobs and "native_repeat" in reference_logprobs:
            native_baseline_errors[kind].append(
                abs(reference_logprobs["native"] - reference_logprobs["native_repeat"])
            )
    for group in distribution_groups:
        position = group["position"]
        prefix = tuple(group["prefix"])
        group["logprob_coverage"] = {}
        for kind in group["kinds"]:
            key = kind, position, prefix
            expected_count = group_expected[key]
            coverage = {}
            for mode in other_outputs:
                matches = group_matches[key][mode]
                ratio = matches / expected_count if expected_count else 0.0
                coverage[mode] = {
                    "matches": matches,
                    "expected": expected_count,
                    "coverage": ratio,
                    "status": (
                        "not_applicable"
                        if not expected_count
                        else "checked"
                        if matches >= 10 and ratio >= 0.1
                        else "insufficient_coverage"
                    ),
                }
            group["logprob_coverage"][kind] = coverage

    matched_by_kind = {
        kind: {mode: matched[kind, mode] for mode in other_outputs} for kind in affected
    }
    unvalidated = set()
    for kind in affected:
        if expected[kind] and not compared[kind]:
            unvalidated.add(kind)
        for mode in other_outputs:
            matches = matched_by_kind[kind][mode]
            if expected[kind] > 0 and (
                matches == 0 or matches < 10 or matches / expected[kind] < 0.1
            ):
                unvalidated.add(kind)
    for kind in ("accepted", "rejected"):
        for mode in other_outputs:
            expected_count = expected[kind]
            matches = matched_by_kind[kind][mode]
            coverage = matches / expected_count
            assert matches >= 10 and coverage >= 0.2, (
                f"Insufficient {kind} logprob coverage at {mode}: "
                f"{matches}/{expected_count} ({coverage:.1%})"
            )
    logprob_report = {}
    for kind in affected:
        for mode in other_outputs:
            expected_count = expected[kind]
            matches = matched_by_kind[kind][mode]
            errors = logprob_errors.get((kind, mode), [])
            coverage = matches / expected_count if expected_count else 0.0
            drift = max(errors, default=0.0)
            assert math.isfinite(drift)
            native_target_drift = max(native_target_errors[kind], default=0.0)
            native_baseline_drift = max(native_baseline_errors[kind], default=0.0)
            numerical_checked = check_numerical_equivalence or mode in (
                "native",
                "native_repeat",
            )
            if numerical_checked:
                assert drift <= 0.1, (
                    f"{kind} logprob drift at {mode}: {drift}; "
                    f"native/target drift: {native_target_drift}; errors={errors}"
                )
            if (
                not check_numerical_equivalence
                and mode == "native"
                and native_baseline_errors[kind]
            ):
                assert native_baseline_drift <= 0.1, (
                    f"{kind} native/native_repeat logprob drift: "
                    f"{native_baseline_drift}"
                )
            logprob_report[f"{kind}:{mode}"] = {
                "reached": reached_positions[kind],
                "visible": expected_count,
                "output_missing": missing_positions[kind],
                "matches": matches,
                "expected": expected_count,
                "missing": expected_count - matches,
                "coverage": coverage,
                "status": (
                    "not_applicable"
                    if not expected_count
                    else "insufficient_coverage"
                    if matches == 0 or matches < 10 or coverage < 0.1
                    else "checked"
                ),
                "median_absolute_error": median(errors) if errors else None,
                "p95_absolute_error": (
                    sorted(errors)[int(0.95 * (len(errors) - 1))] if errors else None
                ),
                "max_absolute_error": drift if errors else None,
                "native_target_max_absolute_error": native_target_drift,
                "native_repeat_max_absolute_error": native_baseline_drift,
                "numerical_equivalence_checked": numerical_checked,
                "check_scope": (
                    "batch_invariant"
                    if check_numerical_equivalence
                    else "native_logprob"
                    if numerical_checked
                    else "structure_only"
                ),
            }
    return {
        "events": len(events),
        "unique_requests": len({key[0] for key in event_keys}),
        "unique_rounds": len(event_keys),
        "reached_events": reached_events,
        "comparison_positions": len(event_logprobs),
        "reached_positions": dict(reached_positions),
        "visible_positions": dict(expected),
        "missing_positions": dict(missing_positions),
        "missing_outputs": missing_outputs,
        "unvalidated_categories": sorted(unvalidated),
        "distribution_groups": distribution_groups,
        "logprobs": logprob_report,
    }


def _splice_sequence_output(request_id, tokens, logprobs):
    completion = CompletionOutput(
        index=0,
        text="",
        token_ids=list(tokens),
        cumulative_logprob=sum(logprobs),
        logprobs=[
            {token: Logprob(logprob)}
            for token, logprob in zip(tokens, logprobs, strict=True)
        ],
        finish_reason="stop",
    )
    return RequestOutput(request_id, None, [], None, [completion], True)


def _splice_test_output(request_id, second_logprob):
    return _splice_sequence_output(
        request_id, [10, 20, 31], [-0.1, -0.15, second_logprob]
    )


def _splice_probe_events(start):
    common = {
        "start": start,
        "native_draft": [10, 20, 30, 32],
        "draft": [10, 20, 31, 33],
        "first_difference": 2,
        "prefix_len": 1,
    }
    return [
        {
            **common,
            "request_id": f"req-{index}",
            "request_lifecycle": f"lifecycle-{index}",
            "proposal_seq": 0,
            "accepted": 3,
            "verified": 3,
            "rejected": False,
        }
        for index in range(10)
    ] + [
        {
            **common,
            "request_id": f"req-{index}",
            "request_lifecycle": f"lifecycle-{index}",
            "proposal_seq": 0,
            "accepted": 2,
            "verified": 3,
            "rejected": True,
        }
        for index in range(10, 20)
    ]


def _splice_nonzero_start_case(logprob_position=None, accepted_token_mutation=False):
    base_tokens = [1, 2, 3, 10, 20, 31, 40]
    base_logprobs = [-0.01, -0.02, -0.03, -0.1, -0.15, -0.2, -0.25]
    splice_tokens = list(base_tokens)
    splice_tokens[5] = 31
    splice_logprobs = list(base_logprobs)
    if accepted_token_mutation:
        splice_tokens[5] = 99
    if logprob_position is not None:
        splice_logprobs[logprob_position] = -10.0
    outputs_by_mode = {
        "target": [
            _splice_sequence_output(f"req-{index}", base_tokens, base_logprobs)
            for index in range(20)
        ],
        "native": [
            _splice_sequence_output(f"req-{index}", base_tokens, base_logprobs)
            for index in range(20)
        ],
        "splice": [
            _splice_sequence_output(f"req-{index}", splice_tokens, splice_logprobs)
            for index in range(20)
        ],
    }
    return outputs_by_mode, _splice_probe_events(start=3)


def _splice_random_rejected_case():
    outputs_by_mode = {mode: [] for mode in ("target", "native", "splice")}
    events = []
    for index in range(100):
        rejected_after = index < 50
        sampled = 40 + index % 2
        tokens = [1, 2, 3, 10, 21, 31, sampled]
        if not rejected_after:
            tokens[4] = 30 + index % 2
        logprobs = [-0.01, -0.02, -0.03, -0.1, -0.15, -0.2, -0.25]
        for outputs in outputs_by_mode.values():
            outputs.append(_splice_sequence_output(f"req-{index}", tokens, logprobs))
        accepted = 3 if rejected_after else 1
        events.append(
            {
                "request_id": f"req-{index}",
                "request_lifecycle": f"lifecycle-{index}",
                "proposal_seq": 0,
                "start": 3,
                "native_draft": [10, 20, 30, 32],
                "draft": [10, 21, 31, 33],
                "first_difference": 1,
                "prefix_len": 1,
                "accepted": accepted,
                "verified": accepted + 1,
                "rejected": True,
            }
        )
    return outputs_by_mode, events


def test_default_native_logprob_check_rejects_mutation():
    outputs_by_mode, events = _splice_random_rejected_case()
    for output in outputs_by_mode["splice"][:50]:
        completion = output.outputs[0]
        token = completion.token_ids[6]
        completion.logprobs[6][token] = Logprob(-100.7)
    with pytest.raises(AssertionError, match="rejected_after logprob drift at native"):
        check_splice_affected_positions(
            outputs_by_mode, events, check_numerical_equivalence=False
        )


def test_random_switch_requires_both_reference_coverages():
    outputs_by_mode, events = _splice_random_rejected_case()
    report = check_splice_affected_positions(outputs_by_mode, events)
    report = validate_random_switch_coverage(
        report,
        numerical_equivalence=True,
        required_random_groups=1,
        required_rejected_after=10,
    )
    assert len(report["random_rejected_after_groups"]) == 1

    for output in outputs_by_mode["native"][:50]:
        output.outputs[0].logprobs[6] = {}
    report = check_splice_affected_positions(outputs_by_mode, events)
    with pytest.raises(AssertionError, match="rejected_after native"):
        validate_random_switch_coverage(
            report,
            numerical_equivalence=True,
            required_random_groups=1,
            required_rejected_after=10,
        )


def test_default_reports_distribution_check_scope():
    outputs_by_mode, events = _splice_random_rejected_case()
    report = check_splice_affected_positions(
        outputs_by_mode, events, check_numerical_equivalence=False
    )
    report = validate_random_switch_coverage(
        report,
        numerical_equivalence=False,
        required_random_groups=1,
        required_rejected_after=10,
    )
    assert report["random_rejected_after_groups"] == []
    assert report["logprobs"]["rejected_after:target"]["check_scope"] == (
        "structure_only"
    )
    assert report["logprobs"]["rejected_after:native"]["check_scope"] == (
        "native_logprob"
    )
    rejected_groups = [
        group
        for group in report["distribution_groups"]
        if "rejected_after" in group["kinds"]
    ]
    assert rejected_groups[0]["check_type"] == "distribution_unchecked"


def test_splice_affected_logprobs_rejects_mutation():
    outputs_by_mode = {
        "target": [_splice_test_output(f"req-{index}", -0.2) for index in range(20)],
        "native": [_splice_test_output(f"req-{index}", -0.2) for index in range(20)],
        "splice": [_splice_test_output(f"req-{index}", -0.5) for index in range(20)],
    }
    with pytest.raises(AssertionError, match="logprob drift"):
        check_splice_affected_positions(outputs_by_mode, _splice_probe_events(start=0))


@pytest.mark.parametrize(("position", "message"), [(5, "accepted logprob drift")])
def test_splice_affected_rejects_nonzero_start_mutation(position, message):
    outputs_by_mode, events = _splice_nonzero_start_case(position)
    with pytest.raises(AssertionError, match=message):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_ignores_pre_start_mutation():
    outputs_by_mode, events = _splice_nonzero_start_case(logprob_position=2)
    report = check_splice_affected_positions(outputs_by_mode, events)
    assert report["events"] == 20
    assert report["unique_requests"] == 20
    assert report["unique_rounds"] == 20
    assert report["comparison_positions"] == 20
    assert report["reached_positions"] == {"accepted": 10, "rejected": 10}
    assert {group["position"] for group in report["distribution_groups"]} == {5}
    assert report["logprobs"]["accepted:target"]["matches"] == 10
    assert report["unvalidated_categories"] == []
    assert report["logprobs"]["accepted_after:target"]["status"] == "not_applicable"


def test_splice_affected_distinguishes_output_finish_from_missing_output():
    outputs_by_mode, events = _splice_nonzero_start_case()
    outputs_by_mode["splice"].append(
        _splice_sequence_output(
            "req-extra",
            [1, 2, 3, 4, 5, 10, 20],
            [-0.01, -0.02, -0.03, -0.1, -0.15, -0.2, -0.25],
        )
    )
    events.append(
        {
            **events[0],
            "request_id": "req-extra",
            "request_lifecycle": "lifecycle-extra",
            "start": 5,
            "accepted": 2,
            "verified": 3,
            "rejected": True,
        }
    )
    outputs_by_mode["splice"][-1].outputs[0].finish_reason = "abort"
    with pytest.raises(AssertionError, match="Missing output at 7"):
        check_splice_affected_positions(outputs_by_mode, events)

    for finish_reason in ("length", "stop"):
        outputs_by_mode["splice"][-1].outputs[0].finish_reason = finish_reason
        report = check_splice_affected_positions(outputs_by_mode, events)
        assert len(report["missing_outputs"]) == 1
        missing = report["missing_outputs"][0]
        assert missing["reason"] == finish_reason
        assert missing["output_length"] == 7
        assert missing["proposal_seq"] == 0


def test_splice_affected_checks_accepted_draft_token():
    outputs_by_mode, events = _splice_nonzero_start_case(accepted_token_mutation=True)
    with pytest.raises(AssertionError, match="Accepted draft mismatch at 5"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_validates_terminal_trimmed_accepted_tokens():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for event in events[:10]:
        event.update(draft=[10, 20, 31, 40], accepted=4, verified=4, rejected=False)
    for output in outputs_by_mode["splice"][:10]:
        completion = output.outputs[0]
        completion.token_ids.pop()
        completion.logprobs.pop()
        completion.finish_reason = "stop"
    report = check_splice_affected_positions(outputs_by_mode, events)
    assert report["missing_positions"]["accepted_after"] == 10

    for output in outputs_by_mode["splice"][:10]:
        output.outputs[0].finish_reason = "length"
    with pytest.raises(AssertionError, match="Accepted draft extends past output"):
        check_splice_affected_positions(outputs_by_mode, events)
    report = check_splice_affected_positions(
        outputs_by_mode, events, max_output_tokens=6
    )
    assert report["missing_positions"]["accepted_after"] == 10


def test_splice_affected_bounds_fully_trimmed_async_round():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for index in range(20, 30):
        for outputs in outputs_by_mode.values():
            outputs.append(
                _splice_sequence_output(
                    f"req-{index}",
                    [1, 2, 3, 10, 20, 31, 40],
                    [-0.01, -0.02, -0.03, -0.1, -0.15, -0.2, -0.25],
                )
            )
        events.append(
            {
                **events[0],
                "request_id": f"req-{index}",
                "request_lifecycle": f"lifecycle-{index}",
            }
        )
    events[0]["start"] = 7
    outputs_by_mode["splice"][0].outputs[0].finish_reason = "stop"
    with pytest.raises(AssertionError, match="Accepted draft extends past output"):
        check_splice_affected_positions(outputs_by_mode, events)
    report = check_splice_affected_positions(
        outputs_by_mode, events, allow_async_terminal_trim=True
    )
    assert report["missing_positions"]["accepted"] == 1

    outputs_by_mode["splice"][0].outputs[0].finish_reason = "length"
    with pytest.raises(AssertionError, match="Accepted draft extends past output"):
        check_splice_affected_positions(
            outputs_by_mode, events, allow_async_terminal_trim=True
        )
    report = check_splice_affected_positions(
        outputs_by_mode,
        events,
        max_output_tokens=7,
        allow_async_terminal_trim=True,
    )
    assert report["missing_positions"]["accepted"] == 1

    events[0]["start"] = 1000
    outputs_by_mode["splice"][0].outputs[0].finish_reason = "stop"
    with pytest.raises(AssertionError, match="Accepted draft extends past output"):
        check_splice_affected_positions(
            outputs_by_mode, events, allow_async_terminal_trim=True
        )


def test_splice_affected_rejects_wrong_start():
    outputs_by_mode, events = _splice_nonzero_start_case()
    events[0]["start"] -= 1
    with pytest.raises(AssertionError, match="Accepted draft mismatch at 2"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_single_logprob_outlier():
    outputs_by_mode, events = _splice_nonzero_start_case()
    outputs_by_mode["splice"][0].outputs[0].logprobs[5][31] = Logprob(-10.0)
    with pytest.raises(AssertionError, match="logprob drift"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_common_prefix_only_coverage():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for event in events:
        event["accepted"] = 1
        event["verified"] = 2
        event["rejected"] = True
    with pytest.raises(AssertionError, match="Insufficient affected distribution"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_nonfinite_logprob():
    outputs_by_mode, events = _splice_nonzero_start_case()
    outputs_by_mode["splice"][0].outputs[0].logprobs[5][31] = Logprob(float("nan"))
    with pytest.raises(AssertionError, match="Non-finite"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_low_logprob_coverage():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for mode in ("target", "native"):
        for output in outputs_by_mode[mode][1:]:
            output.outputs[0].logprobs[5] = {}
    with pytest.raises(AssertionError, match="coverage"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_covers_later_accept_and_reject():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for event in events[:10]:
        event.update(
            native_draft=[10, 20, 30, 32],
            draft=[10, 21, 31, 33],
            first_difference=1,
            verified=4,
            rejected=True,
        )
    for outputs in outputs_by_mode.values():
        for output in outputs[:10]:
            output.outputs[0].token_ids[4] = 21
            output.outputs[0].logprobs[4] = {21: Logprob(-0.15)}
    report = check_splice_affected_positions(outputs_by_mode, events)
    assert {group["position"] for group in report["distribution_groups"]} == {
        4,
        5,
        6,
    }
    assert report["logprobs"]["accepted_after:target"]["coverage"] == 1.0
    assert report["logprobs"]["rejected_after:target"]["coverage"] == 1.0
    assert report["unvalidated_categories"] == []
    assert report["unique_rounds"] == 20


def test_splice_affected_rejects_later_accepted_token_mutation():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for event in events[:10]:
        event.update(
            native_draft=[10, 20, 30, 32],
            draft=[10, 21, 99, 33],
            first_difference=1,
            verified=3,
            rejected=False,
        )
    for output in outputs_by_mode["splice"][:10]:
        output.outputs[0].token_ids[4] = 21
    with pytest.raises(AssertionError, match="Accepted draft mismatch at 5"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_low_pair_ratio():
    tokens = [1, 2, 3, 10, 20, 31, 40]
    logprobs = [-0.01, -0.02, -0.03, -0.1, -0.15, -0.2, -0.25]
    outputs_by_mode = {}
    for mode in ("target", "native", "splice"):
        outputs = [
            _splice_sequence_output(f"req-{index}", tokens, logprobs)
            for index in range(1000)
        ]
        for output in outputs[10:]:
            output.outputs[0].logprobs[5] = {}
        outputs_by_mode[mode] = outputs
    events = []
    probe_events = _splice_probe_events(start=3)
    for index in range(1000):
        events.append(
            {
                **probe_events[index % len(probe_events)],
                "request_id": f"req-{index}",
                "request_lifecycle": f"lifecycle-{index}",
            }
        )
    with pytest.raises(AssertionError, match="coverage"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_duplicate_events():
    outputs_by_mode, events = _splice_nonzero_start_case()
    with pytest.raises(AssertionError, match="Duplicate probe event"):
        check_splice_affected_positions(outputs_by_mode, events[:3] * 10)


def test_splice_affected_rejects_conflicting_event():
    outputs_by_mode, events = _splice_nonzero_start_case()
    events.append({**events[0], "accepted": 2, "verified": 3, "rejected": True})
    with pytest.raises(AssertionError, match="Duplicate probe event"):
        check_splice_affected_positions(outputs_by_mode, events)


@pytest.mark.parametrize(
    ("start", "finish_reason"),
    [(-1, "stop"), (1000, "stop"), (1000, "length")],
)
def test_splice_affected_rejects_invalid_output_ranges(start, finish_reason):
    outputs_by_mode, events = _splice_nonzero_start_case()
    events[0]["start"] = start
    outputs_by_mode["splice"][0].outputs[0].finish_reason = finish_reason
    with pytest.raises(AssertionError):
        check_splice_affected_positions(outputs_by_mode, events, max_output_tokens=7)


def test_splice_affected_rejects_wrong_rejection_start():
    outputs_by_mode, events = _splice_nonzero_start_case()
    events[0].update(start=2, accepted=2, verified=3, rejected=True)
    with pytest.raises(AssertionError, match="Accepted draft mismatch at 2"):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_output_lifecycle_conflict():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for event in events:
        event["request_id"] = "req-0"
    with pytest.raises(AssertionError):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_rejects_repeated_position_in_new_round():
    outputs_by_mode, events = _splice_nonzero_start_case()
    events.append({**events[0], "proposal_seq": 1})
    with pytest.raises(AssertionError):
        check_splice_affected_positions(outputs_by_mode, events)


def test_splice_affected_allows_valid_multiple_rounds():
    outputs_by_mode, events = _splice_nonzero_start_case()
    for outputs in outputs_by_mode.values():
        for output in outputs:
            completion = output.outputs[0]
            for token, logprob in ((10, -0.3), (20, -0.35), (31, -0.4), (40, -0.45)):
                completion.token_ids.append(token)
                completion.logprobs.append({token: Logprob(logprob)})
    events.append(
        {
            **events[0],
            "start": 7,
            "proposal_seq": 1,
            "accepted": 2,
            "verified": 3,
            "rejected": True,
        }
    )
    report = check_splice_affected_positions(outputs_by_mode, events)
    assert report["unique_requests"] == 20
    assert report["unique_rounds"] == 21


def validate_random_switch_coverage(
    report,
    *,
    numerical_equivalence,
    required_random_groups,
    required_rejected_after,
):
    random_groups = [
        group
        for group in report["distribution_groups"]
        if group["degrees_of_freedom"] > 0
        and group["distinct_tokens"]["target"] > 1
        and group["distinct_tokens"]["splice"] > 1
    ]
    assert len(random_groups) >= required_random_groups, (
        f"Insufficient random affected distribution groups: {len(random_groups)}"
    )
    random_rejected_after = []
    for group in random_groups:
        if "rejected_after" not in group["kinds"]:
            continue
        coverage = group["logprob_coverage"]["rejected_after"]
        if (
            numerical_equivalence
            and group["distinct_tokens"]["native"] > 1
            and all(
                coverage[mode]["status"] == "checked" for mode in ("native", "target")
            )
        ):
            random_rejected_after.append(group)
    report["random_distribution_groups"] = len(random_groups)
    report["random_rejected_after_groups"] = random_rejected_after
    report["numerical_equivalence_checked"] = numerical_equivalence

    visible_rejected_after = report["visible_positions"].get("rejected_after", 0)
    assert visible_rejected_after >= required_rejected_after, (
        f"Insufficient visible rejected_after positions: {visible_rejected_after}"
    )
    if required_rejected_after:
        for mode in ("native", "target"):
            stats = report["logprobs"][f"rejected_after:{mode}"]
            assert stats["matches"] >= required_rejected_after, (
                f"Insufficient rejected_after {mode} matches: {stats['matches']}"
            )
            assert stats["coverage"] >= 0.1 and stats["status"] == "checked", (
                f"Insufficient rejected_after {mode} coverage: {stats}"
            )
    return report


def check_splice_real_switch_sampling(
    async_scheduling,
    batch_invariant,
    vllm_runner,
    monkeypatch,
    *,
    num_speculative_tokens,
    min_match_length,
    max_tree_depth,
    num_samples,
    max_tokens,
    temperature,
    top_k,
    enforce_eager,
    prompt,
    required_random_groups=0,
    required_rejected_after=0,
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    splice_config = {
        "method": "dflash",
        "model": "z-lab/Qwen3-4B-DFlash-b16",
        "num_speculative_tokens": num_speculative_tokens,
        "draft_sample_method": "greedy",
        "rejection_sample_method": "standard",
        "suffix_hybrid_mode": "splice",
        "suffix_hybrid_min_match_length": min_match_length,
        "suffix_decoding_max_tree_depth": max_tree_depth,
        "suffix_decoding_corpus_tokens": 65536,
    }
    native_config = {
        key: value
        for key, value in splice_config.items()
        if not key.startswith("suffix_")
    }
    model = "Qwen/Qwen3-4B-FP8" if current_platform.is_cuda() else "Qwen/Qwen3-4B"
    outputs_by_mode = {}
    splice_events = []
    modes = [("target", None), ("native", native_config)]
    if not batch_invariant:
        modes.append(("native_repeat", native_config))
    modes.append(("splice", splice_config))
    for mode, config in modes:
        runner_kwargs = {}
        if mode == "splice":
            runner_kwargs["worker_extension_cls"] = f"{__name__}.SpliceSamplingProbe"
        with vllm_runner(
            model,
            speculative_config=config,
            async_scheduling=async_scheduling,
            enforce_eager=enforce_eager,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.8,
            disable_log_stats=False,
            max_model_len=256,
            max_num_seqs=256,
            max_logprobs=20,
            **runner_kwargs,
        ) as runner:
            params = [
                SamplingParams(
                    temperature=temperature,
                    top_k=top_k,
                    max_tokens=max_tokens,
                    seed=i,
                    logprobs=3,
                )
                for i in range(num_samples)
            ]
            if mode == "splice":
                runner.llm.collective_rpc("enable_splice_trace")
            outputs = runner.get_llm().chat(
                [[{"role": "user", "content": prompt}]] * num_samples,
                params,
                use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            if config is not None:
                assert compute_acceptance_rate(runner.get_llm().get_metrics()) > 0
            if mode == "splice":
                _, corpus_observed = runner.llm.collective_rpc("read_splice_state")[0]
                assert corpus_observed > 0
                splice_events = runner.llm.collective_rpc("read_splice_trace")[0]
            outputs_by_mode[mode] = outputs
    report = check_splice_affected_positions(
        outputs_by_mode,
        splice_events,
        max_output_tokens=max_tokens,
        check_numerical_equivalence=batch_invariant,
        allow_async_terminal_trim=async_scheduling,
    )
    report = validate_random_switch_coverage(
        report,
        numerical_equivalence=batch_invariant,
        required_random_groups=required_random_groups,
        required_rejected_after=required_rejected_after,
    )
    report.update(
        batch_invariant=envs.VLLM_BATCH_INVARIANT,
        num_speculative_tokens=num_speculative_tokens,
        min_match_length=min_match_length,
        max_tree_depth=max_tree_depth,
        num_samples=num_samples,
        max_output_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        enforce_eager=enforce_eager,
        prompt=prompt,
        async_scheduling=async_scheduling,
        required_random_groups=required_random_groups,
        required_rejected_after=required_rejected_after,
    )
    print("SPLICE_AFFECTED_CHECK=" + json.dumps(report, sort_keys=True))


def _splice_real_switch_params(func):
    return pytest.mark.parametrize(
        "async_scheduling", [False, True], ids=["sync", "async"]
    )(
        pytest.mark.parametrize(
            "batch_invariant",
            [
                False,
                pytest.param(
                    True,
                    marks=pytest.mark.skipif(
                        not current_platform.is_cuda(), reason="requires CUDA"
                    ),
                ),
            ],
            ids=["default", "invariant"],
        )(single_gpu_only(func))
    )


@_splice_real_switch_params
def test_splice_real_switch_preserves_sampling_distribution(
    async_scheduling, batch_invariant, vllm_runner, monkeypatch: pytest.MonkeyPatch
):
    check_splice_real_switch_sampling(
        async_scheduling,
        batch_invariant,
        vllm_runner,
        monkeypatch,
        num_speculative_tokens=3,
        min_match_length=2,
        max_tree_depth=8,
        num_samples=1000,
        max_tokens=8,
        temperature=1.0,
        top_k=3,
        enforce_eager=True,
        prompt="Name a random European capital.",
    )


@_splice_real_switch_params
def test_splice_k15_real_switch_preserves_sampling_distribution(
    async_scheduling, batch_invariant, vllm_runner, monkeypatch: pytest.MonkeyPatch
):
    check_splice_real_switch_sampling(
        async_scheduling,
        batch_invariant,
        vllm_runner,
        monkeypatch,
        num_speculative_tokens=15,
        min_match_length=4,
        max_tree_depth=24,
        num_samples=(
            2000
            if batch_invariant and not async_scheduling
            else 1000
            if batch_invariant
            else 500
        ),
        max_tokens=32,
        temperature=0.8,
        top_k=-1,
        enforce_eager=False,
        prompt=(
            "Repeat this passage exactly, then name a random European capital.\n\n"
            + "The quick brown fox jumps over the lazy dog.\n" * 3
        ),
    )


@_splice_real_switch_params
def test_splice_k15_random_switch_preserves_sampling_distribution(
    async_scheduling, batch_invariant, vllm_runner, monkeypatch: pytest.MonkeyPatch
):
    check_splice_real_switch_sampling(
        async_scheduling,
        batch_invariant,
        vllm_runner,
        monkeypatch,
        num_speculative_tokens=15,
        min_match_length=4,
        max_tree_depth=24,
        num_samples=1000,
        max_tokens=48,
        temperature=0.8,
        top_k=-1,
        enforce_eager=False,
        prompt=(
            "Repeat this passage exactly, then choose one city from Paris, Berlin, "
            "Madrid, Rome, Vienna, and London, followed by one food from pizza, "
            "pasta, sushi, tacos, curry, and salad. Answer with just the city and "
            "food.\n\n" + "The quick brown fox jumps over the lazy dog.\n" * 3
        ),
        required_random_groups=1,
        required_rejected_after=10,
    )


class SpliceShutdownProbe:
    model_runner: "GPUModelRunner"

    def check_splice_shutdown(self):
        runner = self.model_runner
        splice_ref = weakref.ref(runner.splice)
        runner.shutdown()
        gc.collect()
        return runner.splice is None and splice_ref() is None


@single_gpu_only
def test_splice_shutdown_releases_runner_reference(vllm_runner):
    with vllm_runner(
        "Qwen/Qwen3-4B-FP8",
        speculative_config={
            "method": "dflash",
            "model": "z-lab/Qwen3-4B-DFlash-b16",
            "num_speculative_tokens": 3,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
            "suffix_hybrid_mode": "splice",
            "suffix_decoding_corpus_tokens": 65536,
        },
        worker_extension_cls=f"{__name__}.SpliceShutdownProbe",
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.8,
        max_model_len=256,
    ) as runner:
        assert all(runner.llm.collective_rpc("check_splice_shutdown"))


def assert_grammar_distribution_unchanged(counts1: Counter[str], counts2: Counter[str]):
    outcomes = sorted(counts1.keys() | counts2.keys())
    row1 = [counts1[outcome] for outcome in outcomes]
    row2 = [counts2[outcome] for outcome in outcomes]
    _, p, _, _ = chi2_contingency([row1, row2], correction=False)
    assert p > 1e-3, (
        f"Grammar output distributions differ: {counts1=}, {counts2=}, {p=}"
    )
