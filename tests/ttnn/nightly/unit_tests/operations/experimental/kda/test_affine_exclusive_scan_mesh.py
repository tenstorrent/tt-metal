# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Affine exclusive scan on real mesh coordinates: active-only group composition, including empty ranks, with known
affine pairs, and SP resets derived from actual_start over live head/tail slots.

Keep mesh tests separate from the ordinary tests' module-scoped device fixture.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import (
    device_protocol,
    host_protocol,
    initial_state,
    pack_summary,
    to_device,
)
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.sequence_parallel_test_utils import (
    device_shards,
    sp_rank,
)

pytestmark = run_for_blackhole()


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("width", [32, 128])
def test_padding_prefix_empty_and_partial_groups(mesh_device, width):
    # Two heads, four 64-row groups each. Every active summary is (I, (g+1)I): (0, (g+1)I) in complement form.
    eye = torch.eye(width)
    e = torch.zeros(8, width, width).bfloat16()
    b = torch.stack([(g + 1) * eye for _ in range(2) for g in range(4)]).bfloat16()
    initial = torch.stack([10 * eye, 20 * eye])

    def upload(tensor, dtype):
        return ttnn.from_torch(tensor, device=mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)

    # Two SP ranks need a tail slot; an unsplit start never reads it, so it is NaN.
    head = torch.cat([e, b], dim=-1)
    summaries_tt = upload(torch.stack([head, torch.full_like(head, float("nan"))]), ttnn.bfloat16)
    initial_tt = upload(initial, ttnn.float32)
    start = make_actual_start(mesh_device, 0)
    end = make_actual_start(mesh_device, 512)

    def run():
        return ttnn.experimental.kda.affine_exclusive_scan(
            summaries_tt,
            initial_tt,
            4,
            actual_start=start,
            actual_end=end,
            local_rows=256,
            sequence_parallel_axis=0,
            tail_entry_states=initial_tt,
        )

    for _ in range(2):
        ttnn.deallocate(run())
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    entries = run()
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        # Hand-verifiable active group counts, rank 0 then rank 1.
        for length, counts in [(512, (4, 4)), (32, (1, 0)), (96, (2, 0)), (256, (4, 0)), (288, (4, 1)), (32, (1, 0))]:
            source = make_actual_start(mesh_device, length)
            ttnn.copy(source, end)
            ttnn.deallocate(source)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            shards = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(entries)]
            for device_index in range(8):
                active = counts[device_index // 4]
                for head in range(2):
                    for group in range(active):
                        # 0, 1, 1+2, 1+2+3; no model formula copied here.
                        expected = initial[head] + (0, 1, 3, 6)[group] * eye
                        torch.testing.assert_close(shards[device_index][head * 4 + group], expected, rtol=0, atol=0)
    finally:
        ttnn.release_trace(mesh_device, trace)
        for tensor in (entries, summaries_tt, initial_tt, start, end):
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
def test_sp_affine_rectangular_live_slots(mesh_device, axis, dtype):
    """Both supported summary dtypes ignore poisoned inactive head/tail slots."""
    heads, groups, key_dim, value_dim = 2, 4, 32, 64
    local_rows = groups * 4 * 32
    sp_size = tuple(mesh_device.shape)[axis]
    generator = torch.Generator().manual_seed(9134)
    host_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    a = (0.8 * torch.eye(key_dim) + 0.02 * torch.randn(heads * groups, key_dim, key_dim, generator=generator)).to(
        host_dtype
    )
    b = (0.03 * torch.randn(heads * groups, key_dim, value_dim, generator=generator)).to(host_dtype)
    tail_a = (0.7 * torch.eye(key_dim) + 0.03 * torch.randn(heads * groups, key_dim, key_dim, generator=generator)).to(
        host_dtype
    )
    tail_b = (0.04 * torch.randn(heads * groups, key_dim, value_dim, generator=generator)).to(host_dtype)
    head_seed = initial_state(heads, key_dim, value_dim)
    tail_seed = 20 * initial_state(heads, key_dim, value_dim, seed=901)
    # Identical physical payloads on each SP rank cannot model inactive slots:
    # construct rank-specific tensors and replicate them across the TP axis.
    for first_rank in range(sp_size):
        for split_chunk in (4, 9, 12):
            split_group, inside = divmod(split_chunk, 4)
            reset_group = split_group if inside else split_group - 1
            ranks = [[t.clone() for t in (a, b, tail_a, tail_b)] for _ in range(sp_size)]
            expected = []
            for rank in range(sp_size):
                entries = []
                for head in range(heads):
                    state = head_seed[head]
                    for group in range(groups):
                        folded = head * groups + group
                        entries.append(state)
                        if rank == first_rank and group == reset_group:
                            state = (
                                tail_seed[head]
                                if not inside
                                else tail_a[folded].float() @ tail_seed[head] + tail_b[folded].float()
                            )
                        elif rank == first_rank and group > reset_group:
                            state = tail_a[folded].float() @ state + tail_b[folded].float()
                        else:
                            state = a[folded].float() @ state + b[folded].float()
                        if rank == first_rank and group >= split_group + bool(inside):
                            ranks[rank][0][folded] = ranks[rank][1][folded] = torch.nan
                        if rank != first_rank or group < split_group:
                            ranks[rank][2][folded] = ranks[rank][3][folded] = torch.nan
                expected.append(torch.stack(entries))
            dims = [None, None]
            # Packed complement-form [2, N, K, K+V] summaries ([E | B], E = A - I, exact for these values) of every
            # rank, concatenated along N and sharded back by SP rank.
            packed = torch.cat(
                [torch.stack([pack_summary(rank[0], rank[1]), pack_summary(rank[2], rank[3])]) for rank in ranks],
                dim=1,
            ).to(host_dtype)
            dims[axis] = 1
            summaries = ttnn.from_torch(
                packed,
                device=mesh_device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
            )
            head_tt, tail_tt = to_device(head_seed, mesh_device), to_device(tail_seed, mesh_device)
            actual_start = make_actual_start(mesh_device, first_rank * local_rows + local_rows - 32 * split_chunk)
            result = ttnn.experimental.kda.affine_exclusive_scan(
                summaries,
                head_tt,
                groups,
                tail_entry_states=tail_tt,
                actual_start=actual_start,
                sequence_parallel_axis=axis,
                local_rows=local_rows,
            )
            for shard, actual in enumerate(device_shards(result)):
                assert_accurate(
                    expected[sp_rank(shard, mesh_device, axis)],
                    actual,
                    name=f"affine live slots {dtype} rank={first_rank} split={split_chunk}",
                    nrmse_threshold=0.01,
                    pcc_threshold=0.999,
                )
            for tensor in (summaries, head_tt, tail_tt, actual_start, result):
                ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_sp_payload_contracts(mesh_device, expect_error):
    """Missing and stray SP payloads fail at the owning operation boundary."""
    inputs = device_protocol(host_protocol(2, 4, 32, 32), mesh_device)
    seed = to_device(initial_state(2, 32, 32), mesh_device)
    actual_start = make_actual_start(mesh_device, 32)
    head_only = ttnn.experimental.kda.summarize_chunk_recurrence(*inputs, actual_start=actual_start)
    # A sequence-parallel mesh can split at runtime, so the scan needs the tail slot and its seed.
    with expect_error(RuntimeError, "summaries need a tail slot when the sequence-parallel axis has more than one"):
        ttnn.experimental.kda.affine_exclusive_scan(head_only, seed, 1, actual_start=actual_start, local_rows=128)
