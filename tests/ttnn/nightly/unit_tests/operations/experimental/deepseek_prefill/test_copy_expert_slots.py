# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""copy_expert_slots runs many slot copies between the chips of each mesh column at once, byte for byte per DRAM bank,
and touches nothing else.

A slot is an up projection [K, 4096] bfp4_b in the DRAM ND-sharded placement the expert op reads, and a per-expert
output-norm gamma [1, 1, 1, 8192] bf16 DRAM interleaved: Ergo's routed-expert specs, with K = 1024 rather than 8192 to
keep the host work small. Every chip holds one home slot and three spares with different random data, so a copy from
the wrong chip, bank or offset shows. The lists hold several copies per direction, 1 and 2 hops, chips that send and
receive both ways at once, one source read by two copies, and chips that take no part. Launches follow each other with
no host sync, the last with an empty list, on one cached program; after them every spare must hold what the lists
predict and every home slot its own data.
"""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config

HIDDEN, INTER, UP_ROWS = 8192, 4096, 1024
SPARES = 3
MAX_COPIES = 8
# Per launch: (column, source row, direction, hops, spare); direction 0 goes to the next row.
RING_COPIES = [
    [(0, 0, 0, 1, 0), (0, 0, 0, 2, 0), (0, 0, 1, 1, 0), (0, 1, 1, 1, 0), (0, 3, 1, 1, 1), (0, 3, 0, 2, 1)],
    [(0, 1, 1, 2, 2), (0, 2, 0, 2, 2), (0, 2, 1, 1, 2)],
    [],
]
LINEAR_COPIES = [
    [(0, 0, 0, 1, 0), (0, 0, 0, 3, 0), (0, 3, 1, 1, 0), (0, 3, 1, 3, 0), (0, 1, 0, 1, 1), (0, 2, 1, 1, 1)],
    [(0, 1, 1, 1, 2), (0, 2, 0, 1, 2), (0, 0, 0, 2, 2)],
    [],
]


def slot_tensors(mesh_device, seed: int) -> list[ttnn.Tensor]:
    """One slot's up and gamma tensors with random data that differs per chip."""
    rows, cols = tuple(mesh_device.shape)
    generator = torch.Generator().manual_seed(seed)
    specs = [
        ((UP_ROWS, INTER), ttnn.bfloat4_b, routed_expert_weight_memory_config(mesh_device, INTER, True)),
        ((1, HIDDEN), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ]
    return [
        ttnn.from_torch(
            torch.randn(rows, cols, *shape, generator=generator),
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=memory_config,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, 1)),
        )
        for shape, dtype, memory_config in specs
    ]


def shards(slot: list[ttnn.Tensor]) -> list[list[torch.Tensor]]:
    """Every chip's shard of each tensor of ``slot``, in row-major mesh order."""
    return [[ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)] for t in slot]


@pytest.mark.parametrize(
    "mesh_device, device_params, topology, launches",
    [
        ((4, 8), {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}, ttnn.Topology.Ring, RING_COPIES),
        ((4, 1), {"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear, LINEAR_COPIES),
    ],
    ids=["4x8-ring", "4x1-line"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("num_links", [1, 2], ids=["1link", "2link"])
def test_copy_expert_slots(mesh_device, device_params, topology, launches, num_links):
    rows, cols = tuple(mesh_device.shape)
    home, *spares = (slot_tensors(mesh_device, seed) for seed in range(1 + SPARES))
    source, expected = shards(home), [shards(spare) for spare in spares]
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    ready, done = (ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2))
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))

    programs = None
    for copies in launches:
        lists = torch.zeros(rows, cols, 2, 1 + 4 * MAX_COPIES, dtype=torch.int64)
        for first_col, row, direction, hops, spare in copies:
            for col in range(first_col, cols, 2):
                target = (row + (hops if direction == 0 else -hops)) % rows
                words = lists[row, col, direction]
                for kind, (a, b) in enumerate(zip(home, spares[spare])):
                    first = 1 + 4 * int(words[0])
                    words[first : first + 4] = torch.tensor([hops, kind, a.buffer_address(), b.buffer_address()])
                    words[0] += 1
                    expected[spare][kind][target * cols + col] = source[kind][row * cols + col]
        ttnn.experimental.deepseek_prefill.copy_expert_slots(
            ttnn.from_torch(
                lists, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper
            ),
            home,
            ready,
            done,
            num_links=num_links,
            topology=topology,
        )
        programs = programs or mesh_device.num_program_cache_entries()
    assert mesh_device.num_program_cache_entries() == programs, "a new list built a new program"

    for name, slot, want in [("home", home, source)] + [
        (f"spare {i}", *p) for i, p in enumerate(zip(spares, expected))
    ]:
        for kind, (got, chips) in enumerate(zip(shards(slot), want)):
            wrong = [i for i, (g, w) in enumerate(zip(got, chips)) if not torch.equal(g, w)]
            assert not wrong, f"{name} kind {kind} differs on chips {wrong}"
