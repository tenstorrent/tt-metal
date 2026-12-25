# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Mesh chronology summary slots under trace replay; separate from module-scoped device tests.

Every head and tail slot is checked: a slot with a valid segment against the segment oracle, every other slot as the
exact identity, (0, 0) in complement form [E | B], written with init.
"""

from collections import Counter

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from tests.ttnn.integration_tests.kda.recurrent_chunk_scan_test_utils import (
    CHUNK_SIZE,
    PROTOCOL_NAMES,
    device_protocol,
    host_protocol,
    pack_summary,
    summary_oracle,
)
from models.demos.deepseek_v3_d_p.tests.kda.utils import kda_mesh_param
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal

from tests.ttnn.unit_tests.operations.reduce.reduction_graph_utils import captured_graph, core_count

pytestmark = run_for_blackhole()

_CHUNKS_PER_GROUP = 4


def _scalar(device: ttnn.MeshDevice, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int32), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
    )


def _rank(mesh_device: ttnn.MeshDevice, shard_index: int, axis: int) -> int:
    columns = tuple(mesh_device.shape)[1]
    return shard_index // columns if axis == 0 else shard_index % columns


def _assert_slots(
    host: tuple[torch.Tensor, ...],
    summaries: torch.Tensor,
    groups: int,
    segments: tuple[tuple[int, int], tuple[int, int]],
    context: str,
    oracles: dict[tuple[int, int, int], torch.Tensor],
) -> None:
    """``segments`` holds this rank's (begin, end) local chunk ranges of its head and tail segments. ``oracles``
    caches each (folded head, begin, end) segment's expected summary across calls on the same ``host``."""
    dim = host[1].shape[-1]
    identity = pack_summary(torch.eye(dim), torch.zeros(dim, dim)).bfloat16()
    for folded_head in range(summaries.shape[1]):
        group = folded_head % groups
        group_begin = group * _CHUNKS_PER_GROUP
        for slot, (begin, end) in enumerate(segments):
            begin, end = max(begin, group_begin) - group_begin, min(end, group_begin + _CHUNKS_PER_GROUP) - group_begin
            name = f"{context} group={group} slot={slot}"
            actual = summaries[slot, folded_head]
            if begin >= end:
                assert_equal(identity, actual.bfloat16(), name=f"{name} identity", bitwise=True)
                continue
            key = (folded_head, begin, end)
            if key not in oracles:
                segment = tuple(tensor[folded_head : folded_head + 1, begin:end] for tensor in host)
                oracles[key] = pack_summary(*summary_oracle(segment))[0].bfloat16().float()
            assert_accurate(
                oracles[key],
                actual.float(),
                name=name,
                pcc_threshold=0.999,
                nrmse_threshold=0.006,
            )


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize(
    "groups,dim",
    [(1, 32), (1, 128), (4, 32)],
    ids=["g1-one-value-block", "g1-value-blocks", "g4-one-value-block"],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_chronology_summaries_single_capture(
    mesh_device: ttnn.MeshDevice, groups: int, dim: int, device_params: dict, axis: int
) -> None:
    """One trace replays every 32-aligned actual_start over the mesh span and one chunk past it, moving the split
    through every rank and every in-group offset."""
    device = mesh_device
    chunks = groups * _CHUNKS_PER_GROUP
    host = host_protocol(2 * groups, _CHUNKS_PER_GROUP, dim, dim, seed=981)
    inputs = device_protocol(host, device)
    oracles = {}
    actual_start = _scalar(device, 0)

    def run():
        return ttnn.experimental.kda.summarize_chunk_recurrence(
            *inputs, groups_per_head=groups, actual_start=actual_start, sequence_parallel_axis=axis, tail=True
        )

    for _ in range(2):
        ttnn.deallocate(run())
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    summaries = run()
    ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        assert summaries.dtype == ttnn.bfloat16
        assert tuple(summaries.shape) == (2, 2 * groups, dim, 2 * dim)
        partitions = tuple(mesh_device.shape)[axis]
        for start_chunk in range(partitions * chunks + 1):
            source = _scalar(device, 32 * start_chunk)
            ttnn.copy(source, actual_start)
            ttnn.deallocate(source)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            offset = start_chunk % chunks
            first_rank = (start_chunk // chunks) % partitions
            for shard_index, shard in enumerate(ttnn.get_device_tensors(summaries)):
                split = offset != 0 and _rank(mesh_device, shard_index, axis) == first_rank
                # A split rank's first chunks - offset are the chronological head; the rest is the wrapped tail.
                wrap = chunks - offset if split else chunks
                _assert_slots(
                    host,
                    ttnn.to_torch(shard).float(),
                    groups,
                    ((0, wrap), (wrap, chunks if split else wrap)),
                    f"G={groups} K={dim} axis={axis} start_chunk={start_chunk} device={shard_index}",
                    oracles,
                )
    finally:
        ttnn.release_trace(device, trace)


# Hand-derived segments for clipped intervals on 4 ranks (mesh axis 1) of 4 * G chunks, keyed by G. Each case maps a
# rank to its (head, tail) local chunk ranges; unlisted ranks hold no valid chunk.
_FULL = ((0, 4), (0, 0))
_CLIPPED = {
    4: {
        # Split at rank 1 chunk 6 (10 head chunks), interval of 5 chunks: only the head's first 5 chunks are valid.
        "end-inside-head": (16 + 6, 5, {1: ((0, 5), (0, 0))}),
        # Same split, 61 chunks: ranks 2, 3, 0 full; rank 1 keeps its 10 head chunks and the first 3 tail chunks.
        "end-inside-tail": (
            16 + 6,
            61,
            {1: ((0, 10), (10, 13)), 2: ((0, 16), (0, 0)), 3: ((0, 16), (0, 0)), 0: ((0, 16), (0, 0))},
        ),
        # Unsplit start, 20 chunks: rank 0 full, rank 1 four chunks, ranks 2 and 3 empty.
        "empty-ranks": (0, 20, {0: ((0, 16), (0, 0)), 1: ((0, 4), (0, 0))}),
    },
    # One group per head: the production layout the distributed prefix gathers, where every rank's head slot is read.
    1: {
        # Split at rank 1 chunk 1 (3 head chunks), interval of 2 chunks.
        "end-inside-head": (4 + 1, 2, {1: ((0, 2), (0, 0))}),
        # Split at rank 1 chunk 2 (2 head chunks), 15 chunks: ranks 2, 3, 0 full; rank 1 keeps 1 of its 2 tail chunks.
        "end-inside-tail": (4 + 2, 15, {1: ((0, 2), (2, 3)), 2: _FULL, 3: _FULL, 0: _FULL}),
        # Unsplit start, 6 chunks: rank 0 full, rank 1 two chunks, ranks 2 and 3 empty.
        "empty-ranks": (0, 6, {0: _FULL, 1: ((0, 2), (0, 0))}),
    },
}


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("groups,dim", [(4, 32), (1, 128)], ids=["g4-one-value-block", "g1-value-blocks"])
def test_chronology_summaries_clipped_intervals_single_capture(
    mesh_device: ttnn.MeshDevice, device_params: dict, groups: int, dim: int
):
    """actual_end empties whole groups and ranks; their slots must hold the identity, and init=False must leave every
    defined slot unchanged."""
    device, axis = mesh_device, 1
    host = host_protocol(2 * groups, _CHUNKS_PER_GROUP, dim, dim, seed=983)
    inputs = device_protocol(host, device)
    oracles = {}
    span_chunks = 4 * groups * _CHUNKS_PER_GROUP
    actual_start, actual_end = _scalar(device, 0), _scalar(device, 32 * span_chunks)

    def run(init: bool):
        return ttnn.experimental.kda.summarize_chunk_recurrence(
            *inputs,
            groups_per_head=groups,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=axis,
            tail=True,
            init=init,
        )

    for _ in range(2):
        ttnn.deallocate(run(True))
        ttnn.deallocate(run(False))
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    filled, unfilled = run(True), run(False)
    ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        for case, (start_chunk, length, ranks) in _CLIPPED[groups].items():
            for tensor, value in ((actual_start, start_chunk), (actual_end, start_chunk + length)):
                source = _scalar(device, 32 * value)
                ttnn.copy(source, tensor)
                ttnn.deallocate(source)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            for shard_index, (filled_shard, unfilled_shard) in enumerate(
                zip(ttnn.get_device_tensors(filled), ttnn.get_device_tensors(unfilled), strict=True)
            ):
                segments = ranks.get(_rank(mesh_device, shard_index, axis), ((0, 0), (0, 0)))
                context = f"{case} device={shard_index}"
                filled_host, unfilled_host = ttnn.to_torch(filled_shard), ttnn.to_torch(unfilled_shard)
                _assert_slots(host, filled_host.float(), groups, segments, context, oracles)
                for folded_head in range(2 * groups):
                    group_begin = (folded_head % groups) * _CHUNKS_PER_GROUP
                    for slot, (begin, end) in enumerate(segments):
                        if max(begin, group_begin) < min(end, group_begin + _CHUNKS_PER_GROUP):
                            assert_equal(
                                filled_host[slot, folded_head],
                                unfilled_host[slot, folded_head],
                                name=f"{context} init=False defined slot={slot} head={folded_head}",
                                bitwise=True,
                            )
    finally:
        ttnn.release_trace(device, trace)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize(
    "mesh_device,device_params",
    [kda_mesh_param((4, 4), "mesh-4x4", "galaxy4x4-SP4xTP4")],
    indirect=True,
)
def test_flash_summary_state_storage(mesh_device, device_params, parallel):
    """The runtime must allocate exactly one fewer FP32 buffer per worker when the two views alias."""
    host = host_protocol(12, 60, 128, 128, bf16_names={"kd", "q_decay", "final_decay"}, seed=207)
    dram = device_protocol(host, mesh_device)
    inputs = tuple(
        x if name == "final_decay" else ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        for name, x in zip(PROTOCOL_NAMES, dram, strict=True)
    )

    start, end = _scalar(mesh_device, 3 * 1600), _scalar(mesh_device, 3 * (1600 + 2560))
    workers = 96 if parallel else 48
    footprints = []
    for shared in (False, True):
        graph = captured_graph(
            lambda: ttnn.experimental.kda.summarize_chunk_recurrence(
                *inputs,
                actual_start=start,
                actual_end=end,
                sequence_parallel_axis=0,
                emit_outputs=True,
                parallel_paths=parallel,
                share_state_storage=shared,
            )
        )
        buffers = [node["params"] for node in graph if node["node_type"] == "dataflow_buffer_allocate"]
        assert buffers and all(core_count(x["core_range_set"]) == workers for x in buffers)
        footprints.append(Counter(int(x["size"]) for x in buffers))
    separate, shared = footprints
    # Two paths per serial worker and one per parallel worker. Each
    # contains four FP32 tiles holding a 128 by 32 state column.
    assert separate == shared + Counter({4 * 4096 * (1 if parallel else 2): 1})


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        kda_mesh_param((4, 4), "mesh-4x4", "galaxy4x4-SP4xTP4"),
        kda_mesh_param((2, 4), "mesh-2x4", "loudbox-TP2xSP4"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("parallel_paths", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("share_state", [False, True], ids=["separate", "shared"])
def test_emitted_summary_with_spilled_decay_under_trace(
    mesh_device: ttnn.MeshDevice, device_params: dict, parallel_paths, share_state
):
    """Compare both multicast schedules across empty ranks and a restart within the output stream."""
    axis = 0 if mesh_device.shape[0] == 4 else 1
    host = host_protocol(2, _CHUNKS_PER_GROUP, 128, 128, bf16_names={"kd", "q_decay", "final_decay"}, seed=207)
    dram = device_protocol(host, mesh_device)
    # A mixed-placement scan can deliver k_dec_t and final_decay from the writer in parallel with the reader.
    mixed = tuple(
        x if name == "final_decay" else ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        for name, x in zip(PROTOCOL_NAMES, dram, strict=True)
    )
    actual_start = _scalar(mesh_device, 0)
    actual_end = _scalar(mesh_device, 4 * _CHUNKS_PER_GROUP * CHUNK_SIZE)

    def run(inputs, *, parallel=False, shared=False):
        return ttnn.experimental.kda.summarize_chunk_recurrence(
            *inputs,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=axis,
            tail=True,
            init=True,
            emit_outputs=True,
            parallel_paths=parallel,
            share_state_storage=shared,
        )

    def _shards(outputs):
        for shard in zip(*(ttnn.get_device_tensors(x) for x in outputs), strict=True):
            yield tuple(ttnn.to_torch(tensor) for tensor in shard)

    for inputs, parallel, shared in ((dram, False, False), (mixed, parallel_paths, share_state)):
        for tensor in run(inputs, parallel=parallel, shared=shared):
            ttnn.deallocate(tensor)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    reference, candidate = run(dram), run(mixed, parallel=parallel_paths, shared=share_state)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        oracles = {}
        intervals = {
            **_CLIPPED[1],
            # The writer must drain the split rows immediately after chunk 0, before reserving inputs for chunk 2.
            "reset-after-first": (3, 16, {0: ((0, 1), (1, 4)), 1: _FULL, 2: _FULL, 3: _FULL}),
            "one-chunk": (11, 1, {2: ((0, 1), (0, 0))}),
        }
        for case, (start, length, ranks) in intervals.items():
            for dst, chunk in ((actual_start, start), (actual_end, start + length)):
                src = _scalar(mesh_device, chunk * CHUNK_SIZE)
                ttnn.copy(src, dst)
                ttnn.deallocate(src)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            for idx, (ref, got) in enumerate(zip(_shards(reference), _shards(candidate), strict=True)):
                label = f"{case} device={idx}"
                segments = ranks.get(_rank(mesh_device, idx, axis), ((0, 0), (0, 0)))
                _assert_slots(host, got[0].float(), 1, segments, label, oracles)
                assert_equal(ref[0], got[0], name=f"{label} summary", bitwise=True)
                # Only populated rows are defined. Empty ranks publish identity slots and no FP32 outputs.
                rows = max(end for _, end in segments) * CHUNK_SIZE
                if rows:
                    assert_equal(ref[1][:, :, :rows], got[1][:, :, :rows], name=f"{label} terms", bitwise=True)
                    assert_equal(ref[2], got[2], name=f"{label} final E", bitwise=True)
                    assert_equal(ref[3], got[3], name=f"{label} final B", bitwise=True)
    finally:
        ttnn.release_trace(mesh_device, trace)
