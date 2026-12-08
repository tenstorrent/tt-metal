# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summaries, their exclusive prefix and the recurrent scan derive SP resets from actual_start on real mesh
coordinates.

Every physical rank and TP replica is checked, including live compact-summary slots and group-aligned tail
reseeding. Keep mesh tests separate from the ordinary tests' module-scoped device fixture.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import (
    device_protocol,
    group_summary_nd_sharded,
    host_protocol,
    initial_state,
    recurrent_oracle,
    segmented_summary_oracle,
    summary_oracle,
    to_device,
    unpack_summary,
)
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.sequence_parallel_test_utils import (
    assert_immutable,
    device_shards,
    sp_rank,
)

pytestmark = run_for_blackhole()


def _rank_oracle(
    host: tuple[torch.Tensor, ...],
    head_seed: torch.Tensor,
    tail_seed: torch.Tensor,
    heads: int,
    groups: int,
    chunks: int,
    split: int,
) -> tuple:
    """Expected summary parts, entries, outputs, final states and straddling-group compositions of a rank whose
    chronological head ends at local chunk ``split``."""
    expected_parts = segmented_summary_oracle(host, groups, chunks, split)
    expected_entries, expected_output, expected_final, compositions = [], [], [], {}
    for head in range(heads):
        state = head_seed[head : head + 1]
        for group in range(groups):
            folded = head * groups + group
            group_start = group * chunks
            protocol = tuple(t[folded : folded + 1] for t in host)
            if group_start == split:
                state = tail_seed[head : head + 1]
            expected_entries.append(state)
            inside = split - group_start
            if 0 < inside < chunks:
                head_output, _ = recurrent_oracle(tuple(t[:, :inside] for t in protocol), state)
                tail_output, state = recurrent_oracle(
                    tuple(t[:, inside:] for t in protocol), tail_seed[head : head + 1]
                )
                expected_output.append(torch.cat((head_output, tail_output), dim=1))
                full_a, full_b = summary_oracle(protocol)
                compositions[folded] = (full_a[0], full_b[0])
            else:
                group_output, state = recurrent_oracle(protocol, state)
                expected_output.append(group_output)
            expected_final.append(state)
    return expected_parts, expected_entries, expected_output, expected_final, compositions


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("groups,dim", [(1, 32), (4, 32), (4, 128)])
def test_sp_summary_prefix_and_scan(mesh_device: ttnn.MeshDevice, axis: int, groups: int, dim: int) -> None:
    """Noncommuting summaries compose correctly, including unwritten inactive slots.

    Independently scan each host chunk, resetting only at the specified token.
    Fresh allocations change both payload and actual_start without growing cache.
    """
    heads, chunks = 2, 4
    local_rows = groups * chunks * 32
    sp_size = tuple(mesh_device.shape)[axis]
    positions = [
        rank * local_rows + shift
        for rank in range(sp_size)
        for shift in sorted({0, 32, local_rows // 2, local_rows - 32})
    ]
    previous = []
    cache_entries = None
    for generation, actual_start_value in enumerate(positions):
        host = host_protocol(heads * groups, chunks, dim, dim, seed=4301 + generation)
        head_seed = initial_state(heads, dim, dim, seed=5301 + generation)
        tail_seed = 20 * initial_state(heads, dim, dim, seed=6301 + generation)
        inputs = list(device_protocol(host, mesh_device))
        head_tt, tail_tt = to_device(head_seed, mesh_device), to_device(tail_seed, mesh_device)
        actual_start = make_actual_start(mesh_device, actual_start_value)
        owned = [*inputs, head_tt, tail_tt, actual_start]
        before = [device_shards(t) for t in owned]
        memory = (
            group_summary_nd_sharded(mesh_device, 2, heads * groups, dim, dim)
            if dim == 128
            else ttnn.DRAM_MEMORY_CONFIG
        )
        summaries = ttnn.experimental.kda.summarize_chunk_recurrence(
            *inputs,
            groups_per_head=groups,
            actual_start=actual_start,
            sequence_parallel_axis=axis,
            memory_config=memory,
            tail=True,
        )
        assert summaries.dtype == ttnn.bfloat16 and summaries.memory_config() == memory
        entries = ttnn.experimental.kda.affine_exclusive_scan(
            summaries,
            head_tt,
            groups,
            tail_entry_states=tail_tt,
            actual_start=actual_start,
            sequence_parallel_axis=axis,
            local_rows=local_rows,
        )
        output, final = ttnn.experimental.kda.recurrent_chunk_scan(
            *inputs,
            entries,
            groups_per_head=groups,
            tail_entry_states=tail_tt,
            actual_start=actual_start,
            sequence_parallel_axis=axis,
        )
        ttnn.synchronize_device(mesh_device)
        if cache_entries is None:
            cache_entries = mesh_device.num_program_cache_entries()
        else:
            assert mesh_device.num_program_cache_entries() == cache_entries
        assert entries.dtype == final.dtype == ttnn.float32
        assert output.dtype == ttnn.bfloat16
        assert all(t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in (entries, output, final))
        # Per device: head A, head B, tail A, tail B from the packed complement-form [2, N, K, 2K] rows.
        # Every expected value depends only on a rank's split, so each distinct split is computed once.
        oracles = {}
        got_summaries = list(
            zip(*((*unpack_summary(s[0].float()), *unpack_summary(s[1].float())) for s in device_shards(summaries)))
        )
        for shard, (got_entries, got_output, got_final) in enumerate(
            zip(device_shards(entries), device_shards(output), device_shards(final), strict=True)
        ):
            rank = sp_rank(shard, mesh_device, axis)
            first_rank = actual_start_value // local_rows % sp_size
            split = (
                (local_rows - actual_start_value % local_rows) // 32
                if rank == first_rank and actual_start_value % local_rows
                else groups * chunks
            )
            if split not in oracles:
                oracles[split] = _rank_oracle(host, head_seed, tail_seed, heads, groups, chunks, split)
            expected_parts, expected_entries, expected_output, expected_final, compositions = oracles[split]
            for head in range(heads):
                for group in range(groups):
                    folded = head * groups + group
                    group_start = group * chunks
                    inside = split - group_start
                    for part in range(4):
                        live = group_start < split if part < 2 else (group + 1) * chunks > split
                        if live:
                            assert_accurate(
                                expected_parts[part][folded].bfloat16().float(),
                                got_summaries[part][shard][folded].float(),
                                name=f"SP summary rank={rank} group={group} part={part}",
                                nrmse_threshold=0.007,
                                pcc_threshold=0.999,
                            )
                    if 0 < inside < chunks:
                        a, b, tail_a, tail_b = [parts[shard][folded].float() for parts in got_summaries]
                        full_a, full_b = compositions[folded]
                        assert_accurate(
                            full_a, tail_a @ a, name="summary composition A", nrmse_threshold=0.004, pcc_threshold=0.999
                        )
                        assert_accurate(
                            full_b,
                            tail_a @ b + tail_b,
                            name="summary composition B",
                            nrmse_threshold=0.005,
                            pcc_threshold=0.999,
                        )
            for expected, actual, name in (
                (torch.cat(expected_entries), got_entries, "entries"),
                (torch.cat(expected_output), got_output, "outputs"),
                (torch.cat(expected_final), got_final, "final states"),
            ):
                assert_accurate(
                    expected,
                    actual,
                    name=f"SP {name} rank={rank} actual_start={actual_start_value}",
                    nrmse_threshold=0.015,
                    pcc_threshold=0.999,
                )
        assert_immutable(owned, before)
        current = [*owned, summaries, entries, output, final]
        if previous:
            for old, new in zip(previous, current, strict=True):
                assert all(
                    a.buffer_address() != b.buffer_address()
                    for a, b in zip(ttnn.get_device_tensors(old), ttnn.get_device_tensors(new), strict=True)
                ), "fresh cache bindings must use different addresses on every device"
            for tensor in previous:
                ttnn.deallocate(tensor)
        previous = current
    for tensor in previous:
        ttnn.deallocate(tensor)
