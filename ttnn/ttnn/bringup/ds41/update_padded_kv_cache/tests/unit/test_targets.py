# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.update_padded_kv_cache_targets (option targets, deepseek_v41_flash_d_p PF.4): n writes of windows of
one input into one served-cache tensor in ONE program == the n calls deepseek_v41_flash_d_p made before (the tensor form
with an input row window, one per segment), every chip's whole cache byte for byte; one program for every value set of
the same count (the values are runtime args); refusals.

Geometry as the model's packed served writes (tt/compressor.TtServedRows._write_lanes_multi): a cache [slots x layers,
1, rows, width] ROW_MAJOR, ND-sharded one record a DRAM bank (the served layout), on the whole mesh (cluster_axis 0,
tp_axis 1: TP-dedup); the input [1, 1, n window, width] replicated (segment j's server-order rows at [j window, (j + 1)
window)); starts that are chunk-aligned, mid-chunk and 16-row (a ratio-2 compressed start), valid ends clamping inside
a stripe.

Runs on the mesh of the spec (the resident runner's held mesh, BATCH_SHARED):

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_pf4_seg_writes.py"
"""

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)

SLOTS, LAYERS, LAYER = 5, 3, 1
SENTINEL = 0x5A


def _grid(mesh):
    g = mesh.compute_with_storage_grid_size()
    return ttnn.CoreCoord(min(g.x, 11), min(g.y, 10))  # (a Galaxy's 110-core cap, agent rule 18)


def _cache(mesh, rows, width, dtype, rec):
    """[SLOTS LAYERS, 1, rows x chips, width] sharded over every chip along dim 2 (chip-linear r tp + c), ND-sharded
    ``rec`` rows a DRAM bank, filled with a sentinel."""
    sp, tp = tuple(mesh.shape)
    banks = mesh.dram_grid_size().x
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, rec, width],
        grid=grid,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    mc = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)
    if dtype == ttnn.uint8:
        host = torch.full([SLOTS * LAYERS, 1, rows * sp * tp, width], SENTINEL, dtype=torch.uint8)
    else:
        host = torch.full([SLOTS * LAYERS, 1, rows * sp * tp, width], -7.0)
    t = ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    phys = ttnn.MeshShape(sp, tp)
    coords = [ttnn.MeshCoordinate([c[i] for i in range(c.dims())]) for c in ttnn.MeshCoordinateRange(phys)]
    t.update_tensor_topology(ttnn.TensorTopology(phys, [ttnn.PlacementShard(2), ttnn.PlacementShard(2)], coords))
    return t


def _input(mesh, x, dtype):
    """x [SP, n window, width]: mesh row s gets x[s], replicated over the columns."""
    return ttnn.from_torch(
        x.unsqueeze(1),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, None)),
    )


def _u32(mesh, v):
    return ttnn.from_torch(
        torch.tensor([[v]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _bytes(t):
    return [ttnn.to_torch(d).contiguous().view(torch.uint8) for d in ttnn.get_device_tensors(t)]


def _x(sp, rows, width, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype == ttnn.uint8:
        return torch.randint(0, 256, (sp, rows, width), generator=g, dtype=torch.uint8)
    return torch.randn(sp, rows, width, generator=g).bfloat16()


# (width, dtype, stripe rows a chip, cache chunks): the model's compressed KV rows (bf16 512, TP-dedup stripes) and its
# fp8 index-key rows (uint8 192); small stripes keep the caches small
CASES = [(512, ttnn.bfloat16, 32, 6), (192, ttnn.uint8, 64, 4)]


@mesh_parametrize
@pytest.mark.parametrize("case", CASES, ids=["ckv_bf16", "keys_u8"])
def test_targets_equal_per_segment(mesh_device, case):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    width, dtype, stripe, chunks = case
    sp, tp = tuple(mesh.shape)
    window = tp * stripe  # one SP row's rows of a chunk (TP-replicated input)
    chunk = sp * window  # the chunk's rows over the mesh
    rows = chunks * stripe  # cache rows a chip
    rec = 16
    args = dict(layer_idx=LAYER, num_layers=LAYERS, cluster_axis=0, tp_axis=1)
    # per segment (slot, start, valid): chunk-aligned; mid-chunk at a 32-row multiple; a 16-row start (ratio-2);
    # a clamp inside a stripe; the cache's last chunk
    segs = [
        (3, 0, chunk),
        (0, 2 * chunk + 96, 3 * chunk + 96 - 64),
        (4, chunk + 16, 2 * chunk),
        (1, 3 * chunk, 3 * chunk + 32 * (chunk // 64) + 32),
        (2, (chunks - 1) * chunk, chunks * chunk),
    ]
    n = len(segs)
    x = _x(sp, n * window, width, dtype, 11 + width)
    inp = _input(mesh, x, dtype)
    a, b = _cache(mesh, rows, width, dtype, rec), _cache(mesh, rows, width, dtype, rec)
    for j, (slot, start, valid) in enumerate(segs):  # the per-segment path (PACKED_SEG_WRITES=per_segment)
        ttnn.bringup.ds41.update_padded_kv_cache(
            a,
            inp,
            _u32(mesh, slot),
            _u32(mesh, start),
            valid_global=_u32(mesh, valid),
            input_row_offset=j * window,
            input_rows=window,
            max_grid=_grid(mesh),
            **args,
        )
    ttnn.bringup.ds41.update_padded_kv_cache_targets(
        b,
        inp,
        [s[0] for s in segs],
        [s[1] for s in segs],
        [s[2] for s in segs],
        [j * window for j in range(n)],
        window,
        LAYER,
        LAYERS,
        0,
        tp_axis=1,
        max_grid=_grid(mesh),
    )
    ga, gb = _bytes(a), _bytes(b)
    written = 0
    for d, (u, v) in enumerate(zip(ga, gb)):
        assert torch.equal(u, v), f"chip {d}: {int((u != v).any(-1).sum())} rows differ from the per-segment calls"
        written += int((u != (SENTINEL if dtype == ttnn.uint8 else 0)).any(-1).sum())
    assert written > 0

    # new values, the same count: the same program (values are runtime args, rule 20), still equal
    entries = mesh.num_program_cache_entries()
    segs2 = [(1, 0, chunk - 32), (2, chunk, 2 * chunk), (0, 2 * chunk + 16, 3 * chunk)]
    segs2.append((3, (chunks - 1) * chunk, chunks * chunk))
    segs2.append((4, 2 * chunk, 2 * chunk + 32))
    x2 = _x(sp, n * window, width, dtype, 23 + width)
    inp2 = _input(mesh, x2, dtype)
    for j, (slot, start, valid) in enumerate(segs2):
        ttnn.bringup.ds41.update_padded_kv_cache(
            a,
            inp2,
            _u32(mesh, slot),
            _u32(mesh, start),
            valid_global=_u32(mesh, valid),
            input_row_offset=j * window,
            input_rows=window,
            max_grid=_grid(mesh),
            **args,
        )
    before = mesh.num_program_cache_entries()
    ttnn.bringup.ds41.update_padded_kv_cache_targets(
        b,
        inp2,
        [s[0] for s in segs2],
        [s[1] for s in segs2],
        [s[2] for s in segs2],
        [j * window for j in range(n)],
        window,
        LAYER,
        LAYERS,
        0,
        tp_axis=1,
        max_grid=_grid(mesh),
    )
    assert mesh.num_program_cache_entries() == before, "a new value set built a program"
    assert before >= entries
    for d, (u, v) in enumerate(zip(_bytes(a), _bytes(b))):
        assert torch.equal(u, v), f"chip {d}, second values: {int((u != v).any(-1).sum())} rows differ"


@mesh_parametrize
def test_targets_refusals(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    sp, tp = tuple(mesh.shape)
    stripe, chunks, width = 32, 2, 512
    window = tp * stripe
    cache = _cache(mesh, chunks * stripe, width, ttnn.bfloat16, 16)
    inp = _input(mesh, _x(sp, 2 * window, width, ttnn.bfloat16, 1), ttnn.bfloat16)
    args = (window, LAYER, LAYERS, 0)
    with expect_error(RuntimeError, "share slot"):
        ttnn.bringup.ds41.update_padded_kv_cache_targets(
            cache, inp, [1, 1], [0, sp * window], [sp * window, 2 * sp * window], [0, window], *args, tp_axis=1
        )
    with expect_error(RuntimeError, "out of range for num_slots"):
        ttnn.bringup.ds41.update_padded_kv_cache_targets(cache, inp, [SLOTS], [0], [32], [0], *args, tp_axis=1)
    with expect_error(RuntimeError, "must be non-empty, 32-row aligned and inside the input"):
        ttnn.bringup.ds41.update_padded_kv_cache_targets(cache, inp, [0], [0], [32], [window + 32], *args, tp_axis=1)
    with expect_error(RuntimeError, "need one value per target"):
        ttnn.bringup.ds41.update_padded_kv_cache_targets(cache, inp, [0, 1], [0], [32], [0], *args, tp_axis=1)
