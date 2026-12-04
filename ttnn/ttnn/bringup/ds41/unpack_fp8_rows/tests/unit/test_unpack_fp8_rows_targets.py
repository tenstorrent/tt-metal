# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.unpack_fp8_rows_targets (option targets, deepseek_v41_flash_d_p GP.2): n decodes in ONE program
== the n single unpack_fp8_rows calls the model makes (whole_grid, common_values: tt/index_keys._decode under
POS_DYNAMIC), every chip's out tiles byte for byte, rows outside untouched; one program for every value set and
target count (addresses, ranges and the count are runtime values); empty ranges skipped; refusals.

Geometry as a packed chunk's index-key decodes: one served rows tensor (several slot batches, ND-sharded like the
served cache) read at each segment's batch, one bfloat8_b buffer a segment (lane), history prefetches from row 0 and
tail decodes at a mid row (two targets into one buffer at disjoint rows), bands split unevenly over the targets (one
band, several a core, more bands than cores), buffers of two sizes (two index sources).

Runs on the mesh of the spec (the resident runner's held mesh, BATCH_SHARED):

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gp2_glue_batch.py"
"""

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing import determinism
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)
ROW = 192
R = 8192  # served rows a batch
BATCHES = 6
FILL = 3.0


def _program_keys():
    return list(ttnn._ttnn.operations.bringup.ds41.unpack_fp8_rows_program_keys())


def _encode(k: torch.Tensor) -> torch.Tensor:
    """keys [.., 128] -> 192-byte rows (scale = max(amax, 1e-4) / 448; e4m3 of k / scale; an all-zero row all zero)."""
    amax = k.abs().amax(-1, keepdim=True).float()
    scale = amax.clamp(min=1e-4) * (1.0 / 448.0)
    e = (k.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    out = torch.zeros(*k.shape[:-1], ROW, dtype=torch.uint8)
    out[..., :128] = e.view(torch.uint8)
    out[..., 128:132] = scale.float().contiguous().view(torch.uint8)
    out[amax.squeeze(-1) == 0] = 0
    return out


def _keys(chips, seed):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(chips, BATCHES, R, 128, generator=g)
    k[..., :, 5] *= 11.0  # a large channel
    k[..., 3, :] *= 1e-5  # a tiny row
    k[..., 7, :] = 0.0  # a zero (unwritten) row
    return k


def _nd(mesh, shard_rows=16):
    from models.demos.common.prefill.runners.migration import get_num_dram_banks

    banks = get_num_dram_banks(mesh)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, shard_rows, ROW],
        grid=grid,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)


def _rows_dev(mesh, seed):
    chips = mesh.get_num_devices()
    rows = _encode(_keys(chips, seed))
    return ttnn.from_torch(
        rows.reshape(chips * BATCHES, 1, R, ROW).contiguous(),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=_nd(mesh),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def _out(mesh, m):
    chips = mesh.get_num_devices()
    return ttnn.from_torch(
        torch.full((chips, 1, m, 128), FILL),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def _chips(t):
    m = int(t.shape[-2])
    return [ttnn.to_torch(d).float().reshape(m, 128) for d in ttnn.get_device_tensors(t)]


# per target (buffer, batch, row_lo, row_hi): buffer sizes M[buffer]. A history prefetch [0, lo) and the same
# buffer's tail [lo, hi) (disjoint rows of one out), a one-band tail, a long history (more bands than cores), an
# empty range (skipped), the second source's smaller buffers
M = [4096, 4096, 4096, 2048, 2048]
DECODES = [(0, 3, 0, 1536), (0, 3, 1536, 2048), (1, 0, 2048, 2080), (2, 5, 0, 4096), (3, 1, 64, 64), (4, 2, 0, 1024)]
DECODES2 = [(1, 4, 0, 32), (3, 0, 512, 2048), (2, 1, 0, 2560), (0, 2, 4064, 4096)]


def _single(rows, outs, decodes, grid):
    for b, batch, lo, hi in decodes:
        if hi > lo:
            ttnn.bringup.ds41.unpack_fp8_rows(
                rows, outs[b], row_lo=lo, row_hi=hi, batch=batch, max_grid=grid, whole_grid=True, common_values=True
            )


def _targets(rows, outs, decodes, grid):
    ttnn.bringup.ds41.unpack_fp8_rows_targets(
        [rows] * len(decodes),
        [outs[b] for b, _, _, _ in decodes],
        [lo for _, _, lo, _ in decodes],
        [hi for _, _, _, hi in decodes],
        [batch for _, batch, _, _ in decodes],
        [lo for _, _, lo, _ in decodes],
        max_grid=grid,
    )


def _grid(mesh):
    g = mesh.compute_with_storage_grid_size()
    return ttnn.CoreCoord(g.x, g.y)  # (the model's dm_grid outside a region: the whole grid, a non-matmul op)


def _targets_programs(mid, shape):
    return [k for k in _program_keys() if k[:3] == ("unpack", mid, shape) and k[-2] is True]


@mesh_parametrize
def test_unpack_fp8_rows_targets(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    rows = _rows_dev(mesh, 7)
    shape, mid = tuple(int(x) for x in rows.shape), rows.device().id()
    for grid in (_grid(mesh), ttnn.CoreCoord(11, 10)):  # (outside a region, and a region's compute sub-device)
        n_progs = None
        for k, decodes in enumerate((DECODES, DECODES2, DECODES[:2])):
            a = [_out(mesh, m) for m in M]
            b = [_out(mesh, m) for m in M]
            _single(rows, a, decodes, grid)
            _targets(rows, b, decodes, grid)
            progs = len(_targets_programs(mid, shape))
            if k == 0:
                n_progs = progs
            else:  # another value set / target count / first buffer size: no program built
                assert progs == n_progs, f"grid {grid}, values {k}: a program was built ({progs} vs {n_progs})"
            for j, (ta, tb) in enumerate(zip(a, b)):
                for d, (ga, gb) in enumerate(zip(_chips(ta), _chips(tb))):
                    assert torch.equal(
                        ga, gb
                    ), f"grid {grid}, values {k}, buffer {j}, chip {d}: {int((ga != gb).any(-1).sum())} rows differ"
            if k == 0:  # the empty range wrote nothing; a decode wrote something
                assert all(torch.equal(g[:64], torch.full((64, 128), FILL)) for g in _chips(b[3])), "empty wrote"
                assert not torch.equal(_chips(b[2])[0][2048:2080], torch.full((32, 128), FILL)), "nothing decoded"
            for t in a + b:
                ttnn.deallocate(t)

    other = _rows_dev(mesh, 77)
    outs = [_out(mesh, m) for m in M]

    def run(inp):
        _targets(inp, outs, DECODES, _grid(mesh))
        return outs

    determinism.assert_deterministic(lambda: run(rows), lambda: run(other), first=None, label="unpack targets")


@mesh_parametrize
def test_unpack_fp8_rows_targets_refusals(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    rows = _rows_dev(mesh, 3)
    o = _out(mesh, 1024)
    with expect_error(RuntimeError, "write overlapping out rows"):
        ttnn.bringup.ds41.unpack_fp8_rows_targets([rows, rows], [o, o], [0, 32], [64, 96], [0, 1], [0, 32])
    with expect_error(AssertionError, "whole tile rows only"):
        ttnn.bringup.ds41.unpack_fp8_rows_targets([rows], [o], [16], [48], [0], [16])
    with expect_error(AssertionError, "past its 1024 rows"):
        ttnn.bringup.ds41.unpack_fp8_rows_targets([rows], [o], [0], [2048], [0], [0])
    with expect_error(RuntimeError, "need one entry per target"):
        ttnn.bringup.ds41.unpack_fp8_rows_targets([rows, rows], [o], [0], [32], [0], [0])
