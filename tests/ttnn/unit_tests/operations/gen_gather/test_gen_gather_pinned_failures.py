# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Refinement 5: the call forms of ttnn's gather tests that failed with gen_gather swapped in
(ttnn_pinned_test_failures.md), replayed against ttnn.gather on the same inputs.

- spec-less sharded output memory configs: gen_gather must complete the shard spec as stock does
  (same memory config, bit-identical values);
- an output aliasing an operand: same error kind and message;
- the routing / invalid-index call forms (whose ttnn tests assert native-only internals: program-cache
  count after the first call, the native program-factory name in a graph capture) are checked in the
  op's own terms: same values as stock on valid positions, and a repeat of the same call form is a
  program-cache hit (gen_gather's program is reused, no new entry).
"""

import math

import pytest
import torch

import ttnn

from ttnn.operations.gen_gather import gen_gather

L1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
ROW, COL = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _hw(shape, layout):
    if layout == TILE:
        h = math.prod(shape[:-2]) * (-(-shape[-2] // 32) * 32)
        return h, -(-shape[-1] // 32) * 32
    return math.prod(shape[:-1]), shape[-1]


def _align(shape, layout):
    return tuple(-(-v // 32) * 32 for v in shape) if layout == TILE else tuple(shape)


def _sharded(kind, shape, device, layout, orientation=ROW, num_cores=4):
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    h, w = _hw(shape, layout)
    if kind == HS:
        shard = _align((-(-h // num_cores), w), layout)
    else:
        shard = _align((h, -(-w // num_cores)), layout)
    return ttnn.MemoryConfig(kind, ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard, orientation))


def _bits(t):
    t = ttnn.to_torch(t.cpu().to(RM)) if t.layout == TILE else ttnn.to_torch(t)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _both(device, x_shape, idx_shape, layout, x_mc, idx_mc, out_mc, dtype=ttnn.bfloat16, idx_dtype=ttnn.uint32):
    torch.manual_seed(12345)
    tdt = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    x = torch.randn(x_shape, dtype=tdt)
    idx = torch.randint(0, x_shape[-1], idx_shape, dtype=torch.int64)
    xt = ttnn.from_torch(x, layout=layout, dtype=dtype, device=device, memory_config=x_mc)
    it = ttnn.from_torch(idx, layout=layout, dtype=idx_dtype, device=device, memory_config=idx_mc)
    ref = ttnn.gather(xt, -1, index=it, memory_config=out_mc)
    got = gen_gather(xt, -1, index=it, memory_config=out_mc)
    assert str(got.memory_config()) == str(ref.memory_config())
    assert tuple(got.shape) == tuple(ref.shape) and tuple(got.padded_shape) == tuple(ref.padded_shape)
    assert torch.equal(_bits(got), _bits(ref))
    assert torch.equal(_bits(got), _bits(ttnn.from_torch(torch.gather(x, -1, idx), dtype=dtype, layout=RM)))


def _specless(kind):
    return ttnn.MemoryConfig(kind, ttnn.BufferType.L1)


# test_universal_input_tm_gather.py: spec-less sharded outputs ("bad optional access" / "MemoryConfig must have
# Shard Spec specified for sharded memory layout").
@pytest.mark.parametrize("kind", [HS, WS, BS], ids=["height", "width", "block"])
def test_tile_interleaved_to_sharded_no_spec(device, kind):
    _both(device, (1, 1, 128, 128), (1, 1, 128, 64), TILE, L1, L1, _specless(kind))


def test_specless_sharded_output_grid_shrinks_height(device):
    _both(device, (1, 1, 128, 128), (1, 1, 128, 64), TILE, L1, L1, _specless(HS))


@pytest.mark.parametrize("kind", [HS, BS], ids=["height", "block"])
def test_rm_interleaved_to_sharded_no_spec(device, kind):
    _both(device, (1, 1, 32, 128), (1, 1, 32, 64), RM, L1, L1, _specless(kind))


def test_rm_sharded_in_sharded_no_spec_out(device):
    x_s, i_s = (1, 1, 64, 64), (1, 1, 64, 32)
    _both(device, x_s, i_s, RM, _sharded(HS, x_s, device, RM), _sharded(HS, i_s, device, RM), _specless(HS))


@pytest.mark.parametrize("orientation", [ROW, COL], ids=["row", "col"])
@pytest.mark.parametrize(
    "dtype, idx_dtype",
    [(ttnn.bfloat16, ttnn.uint32), (ttnn.float32, ttnn.uint16)],
    ids=["subaligned_out", "subaligned_index"],
)
def test_rm_width_sharded_index_no_spec_out(device, dtype, idx_dtype, orientation):
    grid = device.compute_with_storage_grid_size()
    idx_mc = ttnn.MemoryConfig(
        WS, ttnn.BufferType.L1, ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(24, grid, True), (32, 4), orientation)
    )
    _both(device, (1, 1, 32, 96), (1, 1, 32, 96), RM, L1, idx_mc, _specless(WS), dtype, idx_dtype)


def test_higher_rank_to_sharded_no_spec(device):
    _both(device, (1, 2, 4, 32, 64), (1, 2, 4, 32, 32), TILE, L1, L1, _specless(HS))


@pytest.mark.parametrize(
    "x_shape, idx_shape, layout, in_kind, num_cores, out_kind",
    [
        ((1, 1, 128, 128), (1, 1, 128, 64), TILE, HS, 4, HS),
        ((1, 1, 128, 128), (1, 1, 128, 128), TILE, HS, 4, WS),
        ((1, 1, 128, 128), (1, 1, 128, 128), RM, HS, 4, WS),
        ((1, 1, 32, 49), (1, 1, 32, 49), RM, WS, 1, HS),
    ],
    ids=["TILE_same_layout_H_to_H", "TILE_cross_layout_H_to_W", "RM_cross_layout_H_to_W", "RM_composite_W49_W_to_H"],
)
def test_col_major_orientation_preserved(device, x_shape, idx_shape, layout, in_kind, num_cores, out_kind):
    x_mc = _sharded(in_kind, x_shape, device, layout, COL, num_cores)
    i_mc = _sharded(in_kind, idx_shape, device, layout, COL, num_cores)
    _both(device, x_shape, idx_shape, layout, x_mc, i_mc, _specless(out_kind))


# Derivation grid beyond the pinned forms (each checked against stock): larger shapes, COL_MAJOR hints,
# block grids, an x-only sharded hint, mixed orientations.
@pytest.mark.parametrize("out_kind", [HS, WS, BS], ids=["h", "w", "b"])
@pytest.mark.parametrize(
    "x_shape, idx_shape, layout, hint",
    [
        ((1, 1, 1024, 256), (1, 1, 1024, 256), TILE, None),
        ((1, 1, 4096, 64), (1, 1, 4096, 64), RM, None),
        ((1, 1, 100, 64), (1, 1, 100, 50), TILE, None),
        ((1, 1, 1024, 256), (1, 1, 1024, 256), TILE, ("x", COL)),
        ((1, 1, 128, 128), (1, 1, 128, 64), TILE, ("both", COL)),
    ],
    ids=["tile1024", "rm4096", "tile100x50", "xonly_col", "both_col"],
)
def test_specless_derivation_grid(device, x_shape, idx_shape, layout, hint, out_kind):
    x_mc, i_mc = L1, L1
    if hint is not None:
        x_mc = _sharded(HS, x_shape, device, layout, hint[1])
        if hint[0] == "both":
            i_mc = _sharded(HS, idx_shape, device, layout, hint[1])
    _both(device, x_shape, idx_shape, layout, x_mc, i_mc, _specless(out_kind))


# test_gather_codegen_routing.py::test_gather_refuses_an_output_aliasing_an_operand
def test_refuses_an_output_aliasing_an_operand(device, expect_error):
    shape = [1, 1, 32, 64]
    xt = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE, device=device)
    it = ttnn.from_torch(torch.randint(0, 64, shape, dtype=torch.int32), dtype=ttnn.uint16, layout=TILE, device=device)
    for entry in (ttnn.gather, gen_gather):
        with expect_error(RuntimeError, "must not alias the input tensor"):
            entry(xt, -1, it, out=xt)
        with expect_error(RuntimeError, "must not alias the index tensor"):
            entry(xt, -1, it, out=it)


# test_gather_codegen_routing.py::test_gather_codegen_routing, in the op's own terms.
@pytest.mark.parametrize(
    "shape, dim, idx_shape",
    [
        ([1, 1, 32, 64], -1, [1, 1, 32, 32]),
        ([1, 1, 32, 64], -2, [1, 1, 16, 64]),
        ([1, 32, 64], -1, [1, 32, 32]),
        ([32, 64], -1, [32, 32]),
        ([1, 151936], -1, [1, 151936]),
    ],
    ids=["4d_last", "4d_h", "3d_last", "2d_last", "151936"],
)
def test_routing_forms_repeat_is_a_cache_hit(device, shape, dim, idx_shape):
    axis = dim % len(shape)
    idx_dtype = ttnn.uint16 if shape[axis] <= 65535 else ttnn.uint32
    outs = []
    for it_no in range(2):
        x = torch.rand(shape, dtype=torch.bfloat16)
        idx = torch.randint(0, shape[axis], idx_shape, dtype=torch.int32)
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=RM, device=device)
        it = ttnn.from_torch(idx, dtype=idx_dtype, layout=RM, device=device)
        ref = ttnn.gather(xt, dim, it)
        before = device.num_program_cache_entries()
        got = gen_gather(xt, dim, it)
        if it_no == 1:
            assert device.num_program_cache_entries() == before, "repeat call form missed gen_gather's program cache"
        assert torch.equal(_bits(got), _bits(ref))
        outs.append((xt, it, got))


# test_gather_invalid_indices.py::test_gather_invalid_indices_public_reproduction, in the op's own terms:
# valid positions match, the 2nd and 3rd dispatch are cache hits.
def test_invalid_indices_public_reproduction(device):
    shape, idx_shape, dim = (64, 128), (32, 128), 0
    gen = torch.Generator().manual_seed(55819)
    retained = []
    for iteration in range(3):
        x = ((torch.arange(math.prod(shape)).reshape(shape) % 127) - 190 + 128 * iteration).to(torch.bfloat16)
        index = torch.randint(0, shape[dim], idx_shape, generator=gen, dtype=torch.int64)
        if iteration < 2:
            index.flatten()[torch.tensor([0])] = 0x800000
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        it = ttnn.from_torch(
            index.to(torch.int32), dtype=ttnn.uint32, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        before = device.num_program_cache_entries()
        out = gen_gather(xt, dim, it)
        if iteration > 0:
            assert device.num_program_cache_entries() == before
        valid = index < shape[dim]
        expected = torch.gather(x, dim, index.masked_fill(~valid, 0))
        actual = ttnn.to_torch(out)
        assert actual.shape == expected.shape
        assert torch.equal(actual[valid], expected[valid])
        retained.append((xt, it, out))
