# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.all_to_all_combine_untilize: untilizes the expert-output rows all_to_all_combine reads.

For every device, the rows of (token, local expert) pairs that the dispatch metadata selects must equal the TILE
input's rows, and all_to_all_combine must return the same output from it as from a full ttnn.to_layout untilize.
Other rows are left unwritten by design and are not checked.
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import skip_for_wormhole_b0, skip_for_n_or_less_dev

HIDDEN = 2560


def shard_on_axis(mesh_device, x, axis, dtype):
    """Upload x [group, ...]: slice i to the i-th device along the cluster axis, replicated along the other axis."""
    dims = (0, None) if axis == 0 else (None, 0)
    return ttnn.from_torch(
        x,
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


def hit_rows(metadata, device_idx, experts_per_device):
    """Rows of the [E/D * T, H] expert output that all_to_all_combine reads on device device_idx."""
    tokens = metadata.shape[0]
    rows = set()
    for t in range(tokens):
        for e in metadata[t].tolist():
            if e // experts_per_device == device_idx:
                rows.add((e % experts_per_device) * tokens + t)
    return sorted(rows)


# Batches per device, tokens per batch per device as a function of the dispatch group size, and hidden size.
TOKEN_CASES = {
    # 1 token per device leaves the token count of the dispatch group below 32 (padded last tile row).
    "padded": (1, lambda group_size: 1, HIDDEN),
    "full_tiles": (1, lambda group_size: 32, HIDDEN),
    # 40 tokens per group: 2 token blocks, so 2 planners, the second with a partial block of 8 tokens.
    "multi_planner_partial": (1, lambda group_size: 40 // group_size, HIDDEN),
    # B > 1; the op needs whole tiles per batch when B > 1.
    "batched": (2, lambda group_size: 32, HIDDEN),
    # 4104 tokens per group: 129 token blocks, so 3 planners of 1376 tokens, each reading its metadata in several
    # batches, the last planner ending in a partial block. A narrow row (5 tiles) keeps the host tensors small.
    "long": (1, lambda group_size: 4104 // group_size, 5 * 32),
}


def run_round(
    mesh_device,
    axis,
    mapping,
    experts_per_device,
    select_experts_k,
    batches_per_device,
    seq_per_device,
    hidden,
    num_width_chunks,
    seed,
):
    """Dispatches fresh routing, untilizes a fresh expert output and checks it; returns the tensors to keep alive."""
    num_devices = mesh_device.get_num_devices()
    group_size = tuple(mesh_device.shape)[axis]
    experts = experts_per_device * num_devices
    batch = group_size * batches_per_device if batches_per_device > 1 else 1
    seq = seq_per_device if batches_per_device > 1 else group_size * seq_per_device
    tokens = batch * seq
    gen = torch.Generator().manual_seed(seed)

    x = torch.randn(group_size * batches_per_device, 1, seq_per_device, hidden, generator=gen).to(torch.bfloat16)
    # Distinct top-k experts per token.
    indices = torch.rand(group_size * batches_per_device, 1, seq_per_device, experts, generator=gen).argsort(dim=-1)
    indices = indices[..., :select_experts_k].to(torch.int32)
    # B == 1 gathers the tokens of the group along S, B > 1 along B.
    concat_dim = 1 if batches_per_device > 1 else 2
    dispatched, metadata = ttnn.all_to_all_dispatch(
        shard_on_axis(mesh_device, x, axis, ttnn.bfloat16),
        shard_on_axis(mesh_device, indices, axis, ttnn.uint16),
        mapping,
        cluster_axis=axis,
        output_concat_dim=concat_dim,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.deallocate(dispatched)

    # A different expert output on every device, so a row read from the wrong place cannot match by accident.
    expert_out_host = torch.randn(num_devices * experts_per_device, batch, seq, hidden, generator=gen).to(
        torch.bfloat16
    )
    expert_out = ttnn.from_torch(
        expert_out_host,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )

    untilized = ttnn.all_to_all_combine_untilize(expert_out, metadata, mapping, num_width_chunks=num_width_chunks)
    assert untilized.layout == ttnn.ROW_MAJOR_LAYOUT
    assert tuple(untilized.shape) == (experts_per_device, batch, seq, hidden)

    metadata_per_device = [
        ttnn.to_torch(t).reshape(tokens, select_experts_k) for t in ttnn.get_device_tensors(metadata)
    ]
    untilized_per_device = ttnn.get_device_tensors(untilized)
    for d in range(num_devices):
        rows = hit_rows(metadata_per_device[d], d, experts_per_device)
        assert rows, f"seed {seed} device {d}: no hit rows, the routing does not exercise the op"
        expected = expert_out_host[d * experts_per_device : (d + 1) * experts_per_device].reshape(-1, hidden)
        got = ttnn.to_torch(untilized_per_device[d]).reshape(-1, hidden)
        mismatched = [r for r in rows if not torch.equal(got[r], expected[r])]
        assert (
            not mismatched
        ), f"seed {seed} device {d}: {len(mismatched)} of {len(rows)} hit rows differ, first {mismatched[:4]}"

    def combine(expert_out_row_major):
        return ttnn.all_to_all_combine(
            expert_out_row_major,
            metadata,
            mapping,
            cluster_axis=axis,
            output_shard_dim=concat_dim,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    combined = combine(untilized)
    fully_untilized = ttnn.to_layout(expert_out, ttnn.ROW_MAJOR_LAYOUT)
    combined_ref = combine(fully_untilized)
    for d, (got, ref) in enumerate(zip(ttnn.get_device_tensors(combined), ttnn.get_device_tensors(combined_ref))):
        assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(ref)), f"seed {seed} device {d}: combine output differs"
    return [metadata, expert_out, untilized, combined, fully_untilized, combined_ref]


@skip_for_wormhole_b0("This test is for blackhole")
@skip_for_n_or_less_dev(1)
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL, "fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_shape, axis", [((4, 1), 0), ((1, 8), 1)], ids=["axis0", "axis1"])
@pytest.mark.parametrize("experts_per_device, select_experts_k", [(2, 4), (16, 8)], ids=["epd2", "epd16"])
@pytest.mark.parametrize("token_case", list(TOKEN_CASES))
@pytest.mark.parametrize("num_width_chunks", [None, 5], ids=["default_chunks", "chunks5"])
def test_all_to_all_combine_untilize(
    bh_2d_mesh_device,
    mesh_shape,
    axis,
    experts_per_device,
    select_experts_k,
    token_case,
    num_width_chunks,
):
    # Program cache on: the second round hits the cached program and must patch the new buffer addresses and use
    # the new routing.
    bh_2d_mesh_device.enable_program_cache()
    bh_2d_mesh_device.clear_program_cache()
    mesh_device = bh_2d_mesh_device.create_submesh(ttnn.MeshShape(mesh_shape))
    num_devices = mesh_device.get_num_devices()
    batches_per_device, seq_per_device_of, hidden = TOKEN_CASES[token_case]
    seq_per_device = seq_per_device_of(mesh_shape[axis])

    mapping = ttnn.from_torch(
        torch.eye(num_devices, dtype=torch.int32).repeat_interleave(experts_per_device, dim=0)[None, None],
        device=mesh_device,
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    args = (
        mesh_device,
        axis,
        mapping,
        experts_per_device,
        select_experts_k,
        batches_per_device,
        seq_per_device,
        hidden,
    )
    first_round = run_round(*args, num_width_chunks, seed=0)
    cache_entries = mesh_device.num_program_cache_entries()
    assert cache_entries > 0, "program cache is off, the second round would not exercise the cache-hit path"
    # The first round's tensors stay allocated, so the second round's buffers sit at other addresses.
    run_round(*args, num_width_chunks, seed=1)
    assert mesh_device.num_program_cache_entries() == cache_entries, "second round compiled new programs"
    del first_round
