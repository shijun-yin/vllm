# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.spec_decode.test_suffix_speculator import _make, _propose, _set
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.hybrid.speculator import (
    _hybrid_invalidate_kernel,
    _hybrid_observe_kernel,
    _hybrid_route_publish_kernel,
)

if not current_platform.is_cuda_alike():
    pytest.skip("requires a CUDA-like GPU", allow_module_level=True)

DEVICE = torch.device("cuda")


def _publish(
    model_stats,
    suffix_stats,
    *,
    model=None,
    suffix=None,
    prefix=1,
    route_index=0,
    exploration_interval=0,
    min_expected=0.0,
    k=None,
    stats_k=None,
    num_valid=None,
    match_len=4,
    structured=False,
    num_sampled=1,
    last_state=None,
):
    if model is None:
        model = torch.tensor([[100, 101, 102]], dtype=torch.int64, device=DEVICE)
    if suffix is None:
        suffix = torch.tensor([[1000, 1001]], dtype=torch.int64, device=DEVICE)
    k = model.shape[1] if k is None else k
    stats_k = model_stats.shape[1] if stats_k is None else stats_k
    if num_valid is None:
        num_valid = k - prefix
    output = torch.zeros((1, k), dtype=torch.int64, device=DEVICE)
    if last_state is None:
        last_use_suffix = torch.zeros(3, dtype=torch.bool, device=DEVICE)
        last_buckets = torch.full((3,), -1, dtype=torch.int32, device=DEVICE)
        last_valid = torch.zeros(3, dtype=torch.int32, device=DEVICE)
    else:
        last_use_suffix, last_buckets, last_valid = last_state
    _hybrid_route_publish_kernel[(1,)](
        torch.full((1,), num_valid, dtype=torch.int32, device=DEVICE),
        torch.tensor([match_len], dtype=torch.int32, device=DEVICE),
        torch.zeros(1, dtype=torch.int32, device=DEVICE),
        model,
        model.stride(0),
        suffix,
        suffix.stride(0),
        model_stats,
        suffix_stats,
        torch.full((1,), structured, dtype=torch.bool, device=DEVICE),
        torch.tensor([2], dtype=torch.int64, device=DEVICE),
        torch.full((1,), num_sampled, dtype=torch.int32, device=DEVICE),
        route_index,
        output,
        output.stride(0),
        last_use_suffix,
        last_buckets,
        last_valid,
        MIN_MATCH=4,
        K=k,
        STATS_K=stats_k,
        K_PO2=1 << (k - 1).bit_length(),
        PREFIX=prefix,
        MIN_EXPECTED=min_expected,
        EXPLORATION_INTERVAL=exploration_interval,
    )
    return output, last_use_suffix, last_buckets, last_valid


def _observe(
    model_stats,
    suffix_stats,
    last_use_suffix,
    last_buckets,
    last_valid,
    *,
    k,
    prefix=1,
    slots=(2,),
    structured=False,
    num_sampled=2,
    num_rejected=1,
):
    count = len(slots)
    _hybrid_observe_kernel[(count,)](
        torch.tensor(slots, dtype=torch.int64, device=DEVICE),
        (
            torch.tensor(structured, dtype=torch.bool, device=DEVICE)
            if isinstance(structured, list)
            else torch.full((count,), structured, dtype=torch.bool, device=DEVICE)
        ),
        torch.full((count,), num_sampled, dtype=torch.int32, device=DEVICE),
        torch.full((count,), num_rejected, dtype=torch.int32, device=DEVICE),
        model_stats,
        suffix_stats,
        last_use_suffix,
        last_buckets,
        last_valid,
        K=k,
        K_PO2=1 << (k - 1).bit_length(),
        PREFIX=prefix,
    )


def test_splice_route_maturity_prefix_and_identical_tail():
    model = torch.tensor([[100, 101, 102]], dtype=torch.int64, device=DEVICE)
    suffix = torch.tensor([[1000, 1001]], dtype=torch.int64, device=DEVICE)
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)

    def route():
        return _route_single(model_stats, suffix_stats, model=model, suffix=suffix)

    assert route()
    suffix_stats[3, :, 0] = 8
    suffix_stats[3, :, 1] = 8
    assert not route()
    model_stats[3, :, 1] = 8
    assert route()
    model_stats[3, :, 0] = 8
    assert not route()

    suffix_stats[3, :, 1] = 0
    model[0, 0] = -1
    assert not route()
    model[0, 0] = 100
    suffix.copy_(model[:, 1:])
    assert not route()


@pytest.mark.parametrize(
    ("k", "stats_k"),
    [(3, 3), (5, 5), (15, 15), (3, 5)],
    ids=["k3", "k5", "k15", "dynamic-k3-of-5"],
)
def test_splice_publish_and_observe_last_slot(k, stats_k):
    model = torch.arange(k, dtype=torch.int64, device=DEVICE).unsqueeze(0) + 100
    suffix = torch.arange(k - 1, dtype=torch.int64, device=DEVICE).unsqueeze(0) + 1000
    model_stats = torch.zeros((18, stats_k, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, stats_k, 2), dtype=torch.int64, device=DEVICE)
    output, last_use_suffix, last_buckets, last_valid = _publish(
        model_stats,
        suffix_stats,
        model=model,
        suffix=suffix,
        k=k,
        stats_k=stats_k,
        num_valid=k - 1,
    )
    assert output[0, 0].item() == 100
    assert output[0, 1:].cpu().tolist() == suffix[0].cpu().tolist()
    assert last_use_suffix[2].item()
    assert last_valid[2].item() == k

    _observe(
        model_stats,
        suffix_stats,
        last_use_suffix,
        last_buckets,
        last_valid,
        k=stats_k,
    )
    assert model_stats[3, 0].cpu().tolist() == [1, 1]
    assert model_stats[:3].sum().item() == 0
    assert model_stats[4:].sum().item() == 0
    assert suffix_stats[3, 1].cpu().tolist() == [0, 1]
    assert suffix_stats.sum().item() == 1
    assert last_valid[2].item() == 0


@pytest.mark.parametrize(
    ("num_sampled", "num_rejected"), [(3, 0), (1, 1)], ids=["accept", "reject"]
)
def test_splice_identical_tail_does_not_update_comparison_stats(
    num_sampled, num_rejected
):
    model = torch.tensor([[100, 101, 102]], dtype=torch.int64, device=DEVICE)
    suffix = model[:, 1:].clone()
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    model_stats[3, :, 0] = 1
    model_stats[3, :, 1] = 10
    suffix_stats[3, :, 0] = 4
    suffix_stats[3, :, 1] = 10
    model_before = model_stats.clone()
    suffix_before = suffix_stats.clone()
    _, last_use_suffix, last_buckets, last_valid = _publish(
        model_stats, suffix_stats, model=model, suffix=suffix, num_valid=2
    )
    assert not last_use_suffix[2].item()
    assert last_buckets[2].item() == -1

    _observe(
        model_stats,
        suffix_stats,
        last_use_suffix,
        last_buckets,
        last_valid,
        k=3,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    assert torch.equal(model_stats, model_before)
    assert torch.equal(suffix_stats, suffix_before)


def _route_single(
    model_stats,
    suffix_stats,
    model=None,
    suffix=None,
    prefix=1,
    route_index=0,
    exploration_interval=0,
    min_expected=0.0,
):
    _, last_use_suffix, _, _ = _publish(
        model_stats,
        suffix_stats,
        model=model,
        suffix=suffix,
        prefix=prefix,
        route_index=route_index,
        exploration_interval=exploration_interval,
        min_expected=min_expected,
    )
    return last_use_suffix[2].item()


def test_splice_model_early_rejection_does_not_block_maturity():
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    model_stats[3, :, 0] = torch.tensor([8, 0, 0], device=DEVICE)
    model_stats[3, :, 1] = torch.tensor([8, 8, 0], device=DEVICE)
    suffix_stats[3, :, 0] = 8
    suffix_stats[3, :, 1] = 8

    assert _route_single(model_stats, suffix_stats)


def test_splice_compares_model_and_suffix_in_same_bucket():
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    model_stats[3, :, 0] = 95
    model_stats[3, :, 1] = 100
    model_stats[0, :, 0] = 30
    model_stats[0, :, 1] = 100
    suffix_stats[3, :, 0] = 80
    suffix_stats[3, :, 1] = 100

    assert not _route_single(model_stats, suffix_stats)


def test_splice_bounded_exploration_collects_both_routes():
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    model_stats[3, :, 0] = 95
    model_stats[3, :, 1] = 100
    suffix_stats[3, :, 0] = 80
    suffix_stats[3, :, 1] = 100

    assert not _route_single(model_stats, suffix_stats)
    assert _route_single(model_stats, suffix_stats, exploration_interval=1)

    model_stats[3, :, 0] = 0
    suffix_stats[3, :, 0] = 100
    assert _route_single(model_stats, suffix_stats)
    assert not _route_single(model_stats, suffix_stats, exploration_interval=1)


def test_splice_min_expected_threshold_boundaries():
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    model_stats[3, :, 1] = 100
    suffix_stats[3, :, 0] = 100
    suffix_stats[3, :, 1] = 100
    p = torch.tensor(1 / 102, dtype=torch.float32)
    q = torch.tensor(101 / 102, dtype=torch.float32)
    score = (p + p * q + p * q * q).item()

    assert _route_single(model_stats, suffix_stats)
    assert _route_single(model_stats, suffix_stats, min_expected=0.0)
    assert _route_single(model_stats, suffix_stats, min_expected=score - 1e-6)
    assert _route_single(model_stats, suffix_stats, min_expected=score)
    assert not _route_single(model_stats, suffix_stats, min_expected=score + 1e-6)
    assert not _route_single(model_stats, suffix_stats, min_expected=3.0)
    assert not _route_single(
        model_stats,
        suffix_stats,
        min_expected=score - 1e-6,
        exploration_interval=1,
    )
    assert _route_single(
        model_stats,
        suffix_stats,
        min_expected=score + 1e-6,
        exploration_interval=1,
    )

    suffix_stats[3, :, 1] = 0
    assert _route_single(model_stats, suffix_stats, min_expected=3.0)
    model_stats[3, :, 1] = 0
    suffix_stats[3, :, 1] = 100
    assert not _route_single(model_stats, suffix_stats, min_expected=0.0)


def test_splice_structured_output_skips_only_masked_rows():
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    last_use_suffix = torch.zeros(2, dtype=torch.bool, device=DEVICE)
    last_buckets = torch.full((2,), 3, dtype=torch.int32, device=DEVICE)
    last_valid = torch.full((2,), 2, dtype=torch.int32, device=DEVICE)
    _observe(
        model_stats,
        suffix_stats,
        last_use_suffix,
        last_buckets,
        last_valid,
        k=3,
        slots=(0, 1),
        structured=[False, True],
    )

    assert model_stats[3, 0].cpu().tolist() == [1, 1]
    assert model_stats[3, 1].cpu().tolist() == [0, 1]
    assert model_stats[3, 2:].sum().item() == 0
    assert suffix_stats.sum().item() == 0
    assert last_valid.tolist() == [0, 0]


@pytest.mark.parametrize(("k", "prefix"), [(1, 1), (1, 2)])
def test_splice_small_k_clears_stale_candidate(k, prefix):
    state = (
        torch.full((3,), True, dtype=torch.bool, device=DEVICE),
        torch.full((3,), 3, dtype=torch.int32, device=DEVICE),
        torch.full((3,), k, dtype=torch.int32, device=DEVICE),
    )
    model_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    suffix_stats = torch.zeros((18, 3, 2), dtype=torch.int64, device=DEVICE)
    output, *state = _publish(
        model_stats,
        suffix_stats,
        model=torch.tensor([[100]], dtype=torch.int64, device=DEVICE),
        suffix=torch.tensor([[1000]], dtype=torch.int64, device=DEVICE),
        k=k,
        prefix=prefix,
        num_valid=0,
        last_state=state,
    )

    assert output.item() == 100
    assert not state[0][2].item()
    assert state[1][2].item() == -1
    _observe(model_stats, suffix_stats, *state, k=3, prefix=prefix)
    assert model_stats.sum().item() == 0
    assert suffix_stats.sum().item() == 0
    assert state[2][2].item() == 0

    output, *state = _publish(
        model_stats,
        suffix_stats,
        model=torch.tensor([[100, 101]], dtype=torch.int64, device=DEVICE),
        suffix=torch.tensor([[1000]], dtype=torch.int64, device=DEVICE),
        k=2,
        num_valid=1,
        last_state=state,
    )
    assert output[0].cpu().tolist() == [100, 1000]
    assert state[0][2].item()
    assert state[1][2].item() == 3


def test_splice_zero_k_invalidates_only_current_slots():
    last_valid = torch.ones(4, dtype=torch.int32, device=DEVICE)
    idx_mapping = torch.tensor([0, 2], dtype=torch.int64, device=DEVICE)

    _hybrid_invalidate_kernel[(2,)](last_valid, idx_mapping)

    assert last_valid.cpu().tolist() == [0, 1, 0, 1]


def run_suffix_query(
    history,
    num_tokens,
    prefix=(),
    docs=(),
    min_match=4,
    max_len=64,
):
    spec, req_states = _make(
        num_tokens, 8, 1, max_len, corpus_tokens=1024 if docs else 0
    )
    spec.vllm_config.speculative_config.suffix_hybrid_min_match_length = min_match
    for index, doc in enumerate(docs):
        _set(req_states, 0, [], doc)
        req_states.req_id_to_index = {f"doc-{index}": 0}
        spec.on_requests_finished({f"doc-{index}"})

    _set(req_states, 0, [], history)
    before = req_states.all_token_ids.gpu.clone()
    query_prefix = torch.zeros(
        (1, max(1, len(prefix))), dtype=torch.int64, device=DEVICE
    )
    if prefix:
        query_prefix[0, : len(prefix)] = torch.tensor(
            prefix, dtype=torch.int64, device=DEVICE
        )
    drafts, num_valid = _propose(
        spec,
        req_states,
        [0],
        hybrid=(query_prefix, len(prefix), num_tokens),
    )
    assert torch.equal(req_states.all_token_ids.gpu, before)
    return (
        drafts[0, :num_tokens].tolist(),
        int(num_valid[0]),
        int(spec.match_lens[0].item()),
    )


def test_splice_lookup_changes_continuation_without_mutating_history():
    history = [1, 2, 3, 7, 8, 1, 2, 4, 9, 1, 2]
    assert run_suffix_query(history, 3, min_match=2) == ([4, 9, 1], 3, 2)
    assert run_suffix_query(history, 2, prefix=[3], min_match=2) == ([7, 8], 2, 3)


def test_splice_lookup_requires_full_tail():
    assert run_suffix_query([0, 1, 0, 1, 0], 2, prefix=[1], min_match=2) == (
        [0, 1],
        2,
        2,
    )


def test_splice_corpus_filters_partial_and_short_matches():
    partial_docs = [
        [0, 1, 0, 1, 9],
        [8, 0, 1, 20, 21],
        [8, 0, 1, 30, 31],
        [8, 0, 1, 40, 41],
    ]
    assert run_suffix_query(
        [5, 0, 1, 0], 2, prefix=[1], docs=partial_docs, min_match=2
    ) == ([40, 41], 2, 2)
    short_match_docs = [
        [0, 1, 0, 1, 20, 21],
        [0, 1, 0, 1, 30, 31],
        [0, 1, 0, 1, 40, 41],
        *([[8, 0, 1, 50, 51]] * 4),
    ]
    assert run_suffix_query(
        [5, 0, 1, 0], 2, prefix=[1], docs=short_match_docs, min_match=4
    ) == ([40, 41], 2, 4)


def test_splice_prefix_does_not_read_past_history_allocation():
    assert run_suffix_query([1, 2, 3, 4, 5, 6, 7, 8], 2, prefix=[9, 10], max_len=8) == (
        [8, 8],
        0,
        0,
    )
