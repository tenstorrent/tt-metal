# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""move_expert_slot copies one chip's shard of an expert tensor into another tensor's shard on another chip, byte for
byte per DRAM bank, and touches nothing else.

The tensors have Ergo's routed-expert specs on a 4x8 FABRIC_1D galaxy: an up projection [K, 4096] bfp4_b in the
DRAM ND-sharded placement the expert op reads, and the per-expert output-norm gamma [1, 1, 1, 8192] bf16 DRAM
interleaved. K is 1024 rather than Ergo's 8192: the same shard shape and bank rotation, still dozens of fabric
packets per bank, at an eighth of the host work; test_move_expert_slot_perf.py moves the full size. Every chip's src
and dst shard holds different random data, so a copy from the wrong chip, bank or offset shows. One test walks a
sequence of moves on one dst tensor: same row at 1 hop and at the far end of the row in both directions, same column
at 1 hop and at the far end, and a local copy. After each move the destination shard must equal the source shard; at
the end every shard of dst must equal what the sequence predicts, so a move that wrote anywhere else fails.
"""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config

MESH_SHAPE = (4, 8)
DEVICE_PARAMS = {"fabric_config": ttnn.FabricConfig.FABRIC_1D}
HIDDEN, INTER = 8192, 4096
UP_ROWS = 1024
# (src, dst): row 1 hop, row ends both ways, column 1 hop, column ends, local.
MOVES = [
    ((1, 2), (1, 3)),
    ((2, 0), (2, 7)),
    ((0, 7), (0, 0)),
    ((1, 5), (2, 5)),
    ((3, 6), (0, 6)),
    ((0, 1), (3, 1)),
    ((3, 3), (3, 3)),
]


def expert_tensor(mesh_device, spec: str, seed: int) -> ttnn.Tensor:
    """Random per-chip shards of one routed-expert tensor spec ("up" or "gamma")."""
    rows, cols = MESH_SHAPE
    generator = torch.Generator().manual_seed(seed)
    if spec == "up":
        data = torch.randn(rows, cols, UP_ROWS, INTER, generator=generator)
        dtype, memory_config = ttnn.bfloat4_b, routed_expert_weight_memory_config(mesh_device, INTER, True)
    else:
        data = torch.randn(rows, cols, 1, HIDDEN, generator=generator)
        dtype, memory_config = ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(
        data,
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(0, 1)),
    )


def shards(t: ttnn.Tensor) -> list[torch.Tensor]:
    """Every chip's shard of ``t``, decoded, in row-major mesh order."""
    return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]


def move_semaphores(mesh_device):
    """The op's READY and DONE semaphores over the whole worker grid."""
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return [ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2)]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("spec", ["up", "gamma"])
@pytest.mark.parametrize("num_links", [1, 2], ids=["1link", "2link"])
def test_move_expert_slot(mesh_device, device_params, spec, num_links):
    cols = MESH_SHAPE[1]
    src = expert_tensor(mesh_device, spec, 2026)
    dst = expert_tensor(mesh_device, spec, 2027)
    ready, done = move_semaphores(mesh_device)
    source = shards(src)
    expected = shards(dst)
    for src_coord, dst_coord in MOVES:
        out = ttnn.experimental.deepseek_prefill.move_expert_slot(
            src,
            dst,
            ttnn.MeshCoordinate(src_coord),
            ttnn.MeshCoordinate(dst_coord),
            ready,
            done,
            num_links=num_links,
        )
        assert out.buffer_address() == dst.buffer_address()
        got = ttnn.to_torch(ttnn.get_device_tensors(dst)[dst_coord[0] * cols + dst_coord[1]])
        assert torch.equal(got, source[src_coord[0] * cols + src_coord[1]]), f"move {src_coord} -> {dst_coord}"
        expected[dst_coord[0] * cols + dst_coord[1]] = source[src_coord[0] * cols + src_coord[1]]
    wrong = [i for i, (e, g) in enumerate(zip(expected, shards(dst))) if not torch.equal(e, g)]
    assert not wrong, f"shards {wrong} of dst differ from the moves' prediction"
    assert all(torch.equal(s, g) for s, g in zip(source, shards(src))), "src changed"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_move_expert_slot_rejects(mesh_device, device_params, expect_error):
    src = expert_tensor(mesh_device, "gamma", 1)
    ready, done = move_semaphores(mesh_device)
    with expect_error(RuntimeError, "must share a row or a column"):
        ttnn.experimental.deepseek_prefill.move_expert_slot(
            src,
            expert_tensor(mesh_device, "gamma", 2),
            ttnn.MeshCoordinate(0, 0),
            ttnn.MeshCoordinate(1, 1),
            ready,
            done,
        )
    with expect_error(RuntimeError, "must be different buffers"):
        ttnn.experimental.deepseek_prefill.move_expert_slot(
            src, src, ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 1), ready, done
        )
