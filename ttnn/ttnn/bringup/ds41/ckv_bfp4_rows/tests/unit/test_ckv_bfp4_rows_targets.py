# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.ckv_bfp4_rows_targets (option targets, deepseek_v41_flash_d_p PF.4): n packs in ONE program == the n
single ckv_bfp4_rows calls (deepseek_v41_flash_d_p's per-segment history packs, tt/history_gather._pack_targets), every
chip's record tables byte for byte, rows outside untouched; one program for every value set and target count
(addresses, rows and the count are runtime values); a target with n 0 skipped; refusals.

Geometry as an owned group's packs: one served slab tensor (several slot batches, ND-sharded like the served cache)
read at each segment's batch, one record buffer a segment, histories of different lengths (bands split unevenly over
the targets: one band, several a core, more bands than cores).

Runs on the mesh of the spec (the resident runner's held mesh, BATCH_SHARED):

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_pf4_seg_writes.py"
"""

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing import determinism
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)
FILL = 0xAB
R = 4096  # slab rows a batch (and record rows a buffer)


def _inputs(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 512, generator=g) * torch.pow(2.0, torch.randint(-12, 6, (n, 1), generator=g).float())
    x[:, :16] *= 50.0
    x[2] = 0.0
    return x.bfloat16()


def _grid(mesh):
    g = mesh.compute_with_storage_grid_size()
    return (min(g.x, 11), min(g.y, 10))  # (a Galaxy's 110-core cap, agent rule 18)


def _nd(mesh, shard_rows=16):
    from models.demos.common.prefill.runners.migration import get_num_dram_banks

    banks = get_num_dram_banks(mesh)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, shard_rows, 512],
        grid=grid,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)


def _src(mesh, x):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=_nd(mesh),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _table(mesh):
    return ttnn.from_torch(
        torch.full((1, 1, R, 320), FILL, dtype=torch.uint8),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chips(t):
    return [ttnn.to_torch(d).view(torch.uint8).reshape(R, 320) for d in ttnn.get_device_tensors(t)]


# per target (slab batch, first row, rows): a whole history from 0; a tail at a mid row; one band; a long history
# (more bands than cores); an empty one (skipped)
PACKS = [(3, 0, 1280), (0, 2304, 640), (5, 96, 32), (1, 0, 4096), (2, 64, 0)]
PACKS2 = [(1, 0, 2048), (2, 512, 0), (4, 32, 64), (3, 1024, 2048), (0, 0, 32)]  # (4 packs, as PACKS)


def _run_single(src, tables, packs, mg):
    for (batch, a, n), t in zip(packs, tables):
        if n:
            ttnn.bringup.ds41.ckv_bfp4_rows(src, t, batch * R + a, n, a, max_grid=mg)


def _run_targets(src, tables, packs, mg):
    ttnn.bringup.ds41.ckv_bfp4_rows_targets(
        [src] * len(packs),
        tables,
        [b * R + a for b, a, _ in packs],
        [n for _, _, n in packs],
        [a for _, a, _ in packs],
        max_grid=mg,
    )


@mesh_parametrize
def test_ckv_bfp4_rows_targets(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    built = ttnn._ttnn.operations.bringup.ds41.ckv_bfp4_rows_programs_built
    mesh = mesh_device
    mg = _grid(mesh)
    batches = 6
    src = _src(mesh, _inputs(batches * R, 5).reshape(batches, 1, R, 512))
    for k, packs in enumerate((PACKS, PACKS2)):
        a = [_table(mesh) for _ in packs]
        b = [_table(mesh) for _ in packs]
        _run_single(src, a, packs, mg)
        n_before = built()
        _run_targets(src, b, packs, mg)
        if k == 1:
            assert built() == n_before, "a new value set built a program"
        for j, (ta, tb) in enumerate(zip(a, b)):
            for d, (ga, gb) in enumerate(zip(_chips(ta), _chips(tb))):
                assert torch.equal(ga, gb), f"values {k}, target {j}, chip {d}: {int((ga != gb).any(-1).sum())} rows"
            if packs[j][2] == 0:
                assert all((g == FILL).all() for g in _chips(tb)), f"target {j}: an empty pack wrote"
        for t in a + b:
            ttnn.deallocate(t)

    # another target count: still the same program (the count is a runtime value, rule 20: a fresh chunk's segment
    # count never builds), the same records as single calls
    packs3 = [(2, 0, 96), (4, 128, 512)]
    a, b = [_table(mesh) for _ in packs3], [_table(mesh) for _ in packs3]
    _run_single(src, a, packs3, mg)
    n_before = built()
    _run_targets(src, b, packs3, mg)
    assert built() == n_before, "another target count built a program"
    for j, (ta, tb) in enumerate(zip(a, b)):
        for d, (ga, gb) in enumerate(zip(_chips(ta), _chips(tb))):
            assert torch.equal(ga, gb), f"2 targets, target {j}, chip {d}: {int((ga != gb).any(-1).sum())} rows"

    other = _src(mesh, _inputs(batches * R, 77).reshape(batches, 1, R, 512))
    outs = [_table(mesh) for _ in PACKS]

    def run(inp):
        _run_targets(inp, outs, PACKS, mg)
        return outs

    determinism.assert_deterministic(lambda: run(src), lambda: run(other), first=None, label="rows targets")


@mesh_parametrize
def test_ckv_bfp4_rows_targets_refusals(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    src = _src(mesh, _inputs(2 * R, 3).reshape(2, 1, R, 512))
    t = _table(mesh)
    with expect_error(RuntimeError, "write overlapping record rows"):
        ttnn.bringup.ds41.ckv_bfp4_rows_targets([src, src], [t, t], [0, R], [64, 64], [0, 32])
    with expect_error(AssertionError, "n must be a multiple of 32"):
        ttnn.bringup.ds41.ckv_bfp4_rows_targets([src], [t], [0], [16], [0])
    with expect_error(RuntimeError, "need one entry per target"):
        ttnn.bringup.ds41.ckv_bfp4_rows_targets([src, src], [t], [0], [32], [0])
