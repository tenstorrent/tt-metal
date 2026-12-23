# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Reshape codegen: routing, bit-exactness of the program, edge shapes, sub_core_grids and program-cache keys.

import math
import re

import pytest
import torch

import ttnn

_dm = ttnn._ttnn.operations.data_movement
_force_native = _dm.reshape_force_native
_force_codegen = _dm.reshape_force_codegen

_DRAM = ttnn.DRAM_MEMORY_CONFIG
_L1 = ttnn.L1_MEMORY_CONFIG
_SUB_CORE_GRIDS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6))])

# NaN payloads, +-Inf, -0 and subnormals: values a compute-engine round trip would change.
_SPECIAL16 = [0x7FC0, 0x7FC1, 0xFFC0, 0x7F81, 0x7F80, 0xFF80, 0x8000, 0x0001, 0x007F, 0x8001, 0x0080]
_SPECIAL32 = [
    0x7FC00000,
    0x7FC00001,
    0xFFC00000,
    0x7F800001,
    0x7F800000,
    0xFF800000,
    0x80000000,
    0x00000001,
    0x007FFFFF,
    0x80000001,
    0x00800000,
]

# Float dtypes: (torch dtype handed to from_torch, integer view of its bits).
_FLOAT = {ttnn.bfloat16: (torch.bfloat16, torch.int16), ttnn.float32: (torch.float32, torch.int32)}


# Integer dtypes: full value range, carried in int64 so uint32 keeps its top bit.
_INT_RANGE = {ttnn.int32: (-(1 << 31), (1 << 31) - 1), ttnn.uint32: (0, (1 << 32) - 1), ttnn.uint16: (0, (1 << 16) - 1)}


def _make(shape, dtype):
    torch.manual_seed(0)
    if dtype in _INT_RANGE:
        low, high = _INT_RANGE[dtype]
        return torch.randint(low, high, shape, dtype=torch.int64).to(
            torch.int32 if dtype == ttnn.int32 else torch.int64
        )
    host, bits = _FLOAT[dtype]
    data = torch.randn(shape, dtype=torch.float32).to(host)
    width = 16 if bits == torch.int16 else 32
    special = [v - (1 << width) if v >= 1 << (width - 1) else v for v in (_SPECIAL16 if width == 16 else _SPECIAL32)]
    flat = data.view(bits).flatten()
    idx = torch.arange(0, flat.numel(), max(1, flat.numel() // (8 * len(special))))[: 8 * len(special)]
    flat[idx] = torch.tensor(special, dtype=bits).repeat(8)[: len(idx)]
    return flat.view(host).reshape(shape)


def _assert_bits(expected, actual, dtype):
    actual = actual.reshape(expected.shape)
    if dtype in _FLOAT:
        _, bits = _FLOAT[dtype]
        expected, actual = expected.contiguous().view(bits), actual.to(expected.dtype).contiguous().view(bits)
    else:
        expected, actual = expected.to(torch.int64), actual.to(torch.int64)
    bad = (expected != actual).sum().item()
    assert bad == 0, f"{bad} of {expected.numel()} datums differ"


def _to_device(device, source, dtype, layout, mem=_DRAM):
    return ttnn.from_torch(source, dtype=dtype, layout=layout, device=device, memory_config=mem)


# One case per program. Which program runs is the plan's choice for these shapes on the full grid.
_PATHS = [
    # Tile-row permutation: both widths multiples of 32.
    ("tile_rows", [1, 64, 1024], [1, 64, 8, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ("tile_rows_fp32", [1, 64, 1024], [1, 64, 8, 128], ttnn.float32, ttnn.TILE_LAYOUT),
    ("tile_rows_uint16", [1, 64, 1024], [1, 64, 8, 128], ttnn.uint16, ttnn.TILE_LAYOUT),
    ("tile_rows_int32", [1, 64, 1024], [1, 64, 8, 128], ttnn.int32, ttnn.TILE_LAYOUT),
    # Segment map: a width that is not a multiple of 32.
    ("tile_mapped_bf16", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ("tile_mapped_fp32", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("tile_mapped_uint32", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.uint32, ttnn.TILE_LAYOUT),
    # Sliced segment map: 4 output tiles on a grid of 21 or more cores, each reading 32 source tiles, so every output
    # tile is cut into ranges written by different cores.
    ("tile_mapped_sliced", [1, 1, 4, 1000], [1, 1, 125, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    # LCM: a width change tile rows loses on, run through the compute engine, which copies the bits of every dtype it
    # takes. 64 two-tile chunks against 128 native output tiles: LCM wins by the 5x margin on any grid.
    ("lcm_fp32", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("lcm_bf16", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ("lcm_uint16", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.uint16, ttnn.TILE_LAYOUT),
    ("lcm_int32", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.int32, ttnn.TILE_LAYOUT),
    ("lcm_uint32", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.uint32, ttnn.TILE_LAYOUT),
    # Row-major stick program: dividing widths.
    ("rm_split", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    # Row-major stick program, non-aligned: 6 B source sticks repacked by RISC copies, merged 8 to one and split back.
    ("rm_merge_nonaligned", [5120, 3], [640, 24], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ("rm_split_nonaligned", [640, 24], [5120, 3], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    # Row-major slab program: widths that do not divide, and dividing widths whose stick program does not fit L1.
    ("rm_arbitrary_bf16", [64, 97], [97, 64], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ("rm_slab_dividing", [2, 409600], [4, 204800], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
]


def _check_bit_exact(device, in_shape, out_shape, dtype, layout, in_mem, out_mem):
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, layout, in_mem)
    out = _force_codegen(x, out_shape, memory_config=out_mem)
    assert list(out.shape) == out_shape
    assert out.memory_config().buffer_type == out_mem.buffer_type
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), dtype)


@pytest.mark.parametrize("mem", [_DRAM, _L1], ids=["dram", "l1"])
@pytest.mark.parametrize("path,in_shape,out_shape,dtype,layout", _PATHS, ids=[p[0] for p in _PATHS])
def test_reshape_codegen_bit_exact(device, path, in_shape, out_shape, dtype, layout, mem):
    _check_bit_exact(device, in_shape, out_shape, dtype, layout, mem, mem)


_KEYED = [p for p in _PATHS if p[0] in ("tile_rows", "tile_mapped_fp32", "tile_mapped_sliced", "lcm_fp32", "rm_split")]


@pytest.mark.parametrize("path,in_shape,out_shape,dtype,layout", _KEYED, ids=[p[0] for p in _KEYED])
def test_reshape_codegen_sub_core_grids(device, path, in_shape, out_shape, dtype, layout):
    _check_sub_core_grids(device, in_shape, out_shape, dtype, layout)


def _check_sub_core_grids(device, in_shape, out_shape, dtype, layout):
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, layout, _DRAM)
    out = _force_codegen(x, out_shape, memory_config=_DRAM, sub_core_grids=_SUB_CORE_GRIDS)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), dtype)
    # Auto keeps the caller's grid on the codegen program it just compiled.
    entries = device.num_program_cache_entries()
    out = ttnn.reshape(x, out_shape, memory_config=_DRAM, sub_core_grids=_SUB_CORE_GRIDS)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), dtype)
    assert device.num_program_cache_entries() == entries


# The slab and non-aligned programs size reads and scratch by each side's alignment, which differs between DRAM and L1.
_PLACED = _KEYED + [p for p in _PATHS if p[0] in ("rm_arbitrary_bf16", "rm_merge_nonaligned", "rm_split_nonaligned")]


@pytest.mark.parametrize("in_mem,out_mem", [(_DRAM, _L1), (_L1, _DRAM)], ids=["dram_to_l1", "l1_to_dram"])
@pytest.mark.parametrize("path,in_shape,out_shape,dtype,layout", _PLACED, ids=[p[0] for p in _PLACED])
def test_reshape_codegen_mixed_placement(device, path, in_shape, out_shape, dtype, layout, in_mem, out_mem):
    _check_bit_exact(device, in_shape, out_shape, dtype, layout, in_mem, out_mem)


# Forced tile rows on shapes whose tile padding, rank or outer dims differ from the common head split.
_EDGE = [
    ("h50", [3, 50, 64], [3, 100, 32]),
    ("h33", [7, 33, 64], [7, 66, 32]),
    ("h1", [5, 1, 128], [5, 4, 32]),
    ("rank2", [50, 64], [100, 32]),
    ("rank5", [2, 3, 1, 50, 64], [2, 3, 50, 2, 32]),
    ("odd_outer", [7, 32, 96], [3, 7, 32, 32]),
    ("outer_to_h", [3, 50, 64], [50, 3, 64]),
]
_EDGE_CASES = (
    [(*e, ttnn.bfloat16) for e in _EDGE]
    + [(*e, ttnn.float32) for e in _EDGE if e[0] in ("h50", "rank5", "outer_to_h")]
    + [
        # Unpadded input, tile-padded output height: LCM must refuse it, or its unpadded tile stream lands in the
        # output's padding. With 64 batches LCM's 32 six-tile chunks would beat native by lcm_beats_native, so only
        # the guard keeps forced codegen off LCM.
        ("h_out_pad", [64, 32, 96], [64, 48, 64], ttnn.float32),
    ]
)


@pytest.mark.parametrize(
    "case,in_shape,out_shape,dtype", _EDGE_CASES, ids=[f"{c[0]}-{c[3].name.lower()}" for c in _EDGE_CASES]
)
def test_reshape_codegen_edge_shapes(device, case, in_shape, out_shape, dtype):
    _check_edge_shape(device, in_shape, out_shape, dtype)


def _check_edge_shape(device, in_shape, out_shape, dtype):
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    codegen = _force_codegen(x, out_shape, memory_config=_DRAM)
    native = _force_native(x, out_shape, memory_config=_DRAM)
    assert list(codegen.shape) == out_shape
    assert list(codegen.padded_shape) == list(native.padded_shape)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(codegen), dtype)
    # Native leaves tile padding unspecified unless pad_value is passed; codegen writes zeros there.
    padded = torch.zeros(list(codegen.padded_shape), dtype=source.dtype)
    padded[tuple(slice(0, d) for d in out_shape)] = source.reshape(out_shape)
    _assert_bits(padded, codegen.cpu().to_torch_with_padded_shape(), dtype)


def _rm_aligned_pair(piece_bytes, merge, sticks=512):
    # bf16 sticks of `piece_bytes` and twice that, both alignment multiples: a merge goes short to long, a split back.
    short, long = [sticks, piece_bytes // 2], [sticks // 2, piece_bytes]
    return (short, long) if merge else (long, short)


# (id, in shape, out shape, dtype, layout, expected route). Row-major demotion is decided by stick sizes
# (rm_native_faster) and taken only where native and the stick program fit the static L1 window; the row-major
# cases sit on either side of its aligned-DRAM rule, which demotes merges from a 256 B piece on Blackhole and a 2 KB
# piece on Wormhole and never splits; "native_bh" is native on Blackhole only. TILE demotion is decided by the TILE
# program routing takes: tile rows or LCM where they beat native, the segment map on widths that are not multiples
# of 32.
_ROUTES = [
    ("rm_split_piece_256", *_rm_aligned_pair(256, merge=False), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "codegen"),
    ("rm_merge_piece_128", *_rm_aligned_pair(128, merge=True), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "codegen"),
    ("rm_merge_piece_256", *_rm_aligned_pair(256, merge=True), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "native_bh"),
    ("rm_merge_piece_2048", *_rm_aligned_pair(2048, merge=True), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "native"),
    # Head split: batching cuts source reads 32x.
    ("tile_rows", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, "codegen"),
    # 4-head merge: the cut is only 4x, but each output tile reads 24 fewer padded source tiles.
    ("tile_head_merge", [1, 512, 4, 256], [1, 512, 1024], ttnn.bfloat16, ttnn.TILE_LAYOUT, "codegen"),
    # Width change: tile rows saves only 2x the reads on far fewer cores, and LCM loses as in fp32 below.
    ("tile_width_native", [1, 1, 64, 96], [1, 1, 32, 192], ttnn.bfloat16, ttnn.TILE_LAYOUT, "native"),
    ("tile_width_uint16", [1, 1, 64, 96], [1, 1, 32, 192], ttnn.uint16, ttnn.TILE_LAYOUT, "codegen"),
    # The same width change in fp32: LCM runs its one six-tile chunk on one core while native spreads its six output
    # tiles over six cores, and LCM is not 6x faster, so it stays native.
    ("tile_width_lcm_native", [1, 1, 64, 96], [1, 1, 32, 192], ttnn.float32, ttnn.TILE_LAYOUT, "native"),
    # A width split in fp32: 64 two-tile chunks against 128 native output tiles, so LCM wins by the 5x margin.
    ("tile_split_lcm", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32, ttnn.TILE_LAYOUT, "codegen"),
    ("tile_split_lcm_bf16", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, "codegen"),
    # A width that is not a multiple of 32 takes the segment map.
    ("tile_unaligned_width", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, "codegen"),
]


@pytest.mark.parametrize("case,in_shape,out_shape,dtype,layout,route", _ROUTES, ids=[r[0] for r in _ROUTES])
def test_reshape_codegen_routing(device, case, in_shape, out_shape, dtype, layout, route):
    _check_routing(device, in_shape, out_shape, dtype, layout, route)


def _check_routing(device, in_shape, out_shape, dtype, layout, route):
    if route == "native_bh":
        route = "codegen" if device.arch() == ttnn.device.Arch.WORMHOLE_B0 else "native"
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, layout, _DRAM)
    expected_leg = _force_codegen if route == "codegen" else _force_native
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(expected_leg(x, out_shape, memory_config=_DRAM)), dtype)
    # The expected leg compiled its program; auto taking the other leg would compile a new one.
    entries = device.num_program_cache_entries()
    out = ttnn.reshape(x, out_shape, memory_config=_DRAM)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), dtype)
    assert device.num_program_cache_entries() == entries, f"auto did not take {route}"


# LCM on shapes whose rank or outer dims differ from [1, 1, H, W]: the chunks run over the flattened tile rows, so they
# cross batch boundaries. All win by the 5x margin and route to LCM.
_LCM_EDGE = [
    # 64 -> 32 splits: two-tile chunks against twice as many native output tiles.
    ("batched", [2, 3, 64, 64], [2, 3, 128, 32]),
    ("rank2", [2048, 64], [4096, 32]),
    ("outer_change", [4, 32, 64], [2, 128, 32]),
    # 64 -> 96: each six-tile chunk spans three one-tile-row batches; 48 chunks against 288 native output tiles.
    ("chunk_spans_batches", [144, 32, 64], [3072, 96]),
]
_LCM_EDGE_CASES = [(*e, ttnn.float32) for e in _LCM_EDGE] + [
    (*e, dtype)
    for e in _LCM_EDGE
    if e[0] == "batched"
    for dtype in (ttnn.int32, ttnn.uint32, ttnn.bfloat16, ttnn.uint16)
]


@pytest.mark.parametrize(
    "case,in_shape,out_shape,dtype", _LCM_EDGE_CASES, ids=[f"{c[0]}-{c[3].name.lower()}" for c in _LCM_EDGE_CASES]
)
def test_reshape_codegen_lcm_edge_shapes(device, case, in_shape, out_shape, dtype):
    _check_routing(device, in_shape, out_shape, dtype, ttnn.TILE_LAYOUT, "codegen")


@pytest.mark.parametrize("path,in_shape,out_shape,dtype,layout", _KEYED, ids=[p[0] for p in _KEYED])
def test_reshape_codegen_cache_hit_new_addresses(device, path, in_shape, out_shape, dtype, layout):
    _check_cache_hit_new_addresses(device, in_shape, out_shape, dtype, layout)


def _check_cache_hit_new_addresses(device, in_shape, out_shape, dtype, layout):
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, layout, _DRAM)
    first = _force_codegen(x, out_shape, memory_config=_DRAM)
    entries = device.num_program_cache_entries()
    # The first input and output stay allocated, so the second call runs on new addresses; a cache hit must
    # rebind them.
    other = torch.flip(source, dims=[0]) if source.shape[0] > 1 else torch.flip(source, dims=[-1])
    y = _to_device(device, other, dtype, layout, _DRAM)
    assert y.buffer_address() != x.buffer_address()
    second = _force_codegen(y, out_shape, memory_config=_DRAM)
    assert second.buffer_address() != first.buffer_address()
    assert device.num_program_cache_entries() == entries
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(first), dtype)
    _assert_bits(other.reshape(out_shape), ttnn.to_torch(second), dtype)


def test_reshape_codegen_new_shape_is_new_program(device):
    # Same input and program kind, different output shape: the plan differs, so the key must too.
    in_shape, first_shape, second_shape, dtype = [1, 64, 1024], [1, 64, 8, 128], [1, 64, 16, 64], ttnn.bfloat16
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    _assert_bits(source.reshape(first_shape), ttnn.to_torch(_force_codegen(x, first_shape, memory_config=_DRAM)), dtype)
    entries = device.num_program_cache_entries()
    _assert_bits(
        source.reshape(second_shape), ttnn.to_torch(_force_codegen(x, second_shape, memory_config=_DRAM)), dtype
    )
    assert device.num_program_cache_entries() == entries + 1
    _assert_bits(source.reshape(first_shape), ttnn.to_torch(_force_codegen(x, first_shape, memory_config=_DRAM)), dtype)
    assert device.num_program_cache_entries() == entries + 1


@pytest.mark.parametrize("entry", ["auto", "forced"])
@pytest.mark.parametrize(
    "big_shape,view_shape,out_shape,dtype",
    [
        ([1, 128, 1024], [1, 64, 1024], [1, 64, 8, 128], ttnn.bfloat16),
        ([2, 128, 1024], [2, 64, 1024], [2, 64, 8, 128], ttnn.bfloat16),
        # The view routes to LCM, which checks the buffer against its own page count.
        ([1, 1, 4096, 64], [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32),
    ],
    ids=["b1", "b2", "lcm_fp32"],
)
def test_reshape_codegen_view_on_larger_buffer(device, entry, big_shape, view_shape, out_shape, dtype):
    source = _make(big_shape, dtype)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    # Shrinking the volume with the last dim kept returns a view on x's whole buffer.
    view = ttnn.reshape(x, ttnn.Shape(view_shape))
    assert view.buffer_address() == x.buffer_address()
    # The size check under test runs only on a program cache miss.
    device.clear_program_cache()
    reshape = ttnn.reshape if entry == "auto" else _force_codegen
    out = reshape(view, out_shape, memory_config=_DRAM)
    expected = source.flatten()[: torch.Size(view_shape).numel()].reshape(out_shape)
    _assert_bits(expected, ttnn.to_torch(out), dtype)


def _l1_hog(device, bytes_per_core):
    grid = device.compute_with_storage_grid_size()
    rows = grid.x * grid.y * bytes_per_core // 2048
    return ttnn.from_torch(
        torch.zeros([rows, 1024], dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_L1,
    )


@pytest.mark.parametrize("mem", [_DRAM, _L1], ids=["dram", "l1"])
@pytest.mark.parametrize(
    "path,in_shape,out_shape,dtype,layout",
    [p for p in _PATHS if p[0] == "tile_rows"],
    ids=["tile_rows"],
)
def test_reshape_codegen_program_key_stable_while_full_plan_fits(device, path, in_shape, out_shape, dtype, layout, mem):
    _check_program_key_stable(device, in_shape, out_shape, dtype, layout, mem)


def _check_program_key_stable(device, in_shape, out_shape, dtype, layout, mem):
    # The hog leaves room for the full plan, so the program and its key stay the same.
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, layout, mem)
    out = _force_codegen(x, out_shape, memory_config=mem)
    _assert_bits(expected, ttnn.to_torch(out), dtype)
    ttnn.deallocate(out)
    entries = device.num_program_cache_entries()
    hog = _l1_hog(device, 256 * 1024)
    try:
        out = _force_codegen(x, out_shape, memory_config=mem)
        _assert_bits(expected, ttnn.to_torch(out), dtype)
        assert device.num_program_cache_entries() == entries
        ttnn.deallocate(out)
    finally:
        ttnn.deallocate(hog)


def _l1_hog_leaving(device, free_bytes_per_bank):
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - free_bytes_per_bank) // (32 * 32 * 2)
    if tiles_per_bank <= 0:
        pytest.skip("L1 already has less free space than the test needs")
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles_per_bank * view.num_banks * 32)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        _L1,
    )


def test_reshape_codegen_shrinks_plan_under_l1_pressure(device):
    # Every output tile of this fp32 head split needs 32 source tiles, so no source cap shrinks the staged CB: the
    # full plan's buffers take 301 KiB per core double-buffered and 173 KiB single-buffered, and 240 KiB free fits only
    # the latter.
    in_shape, out_shape, dtype = [1, 256, 4096], [1, 256, 32, 128], ttnn.float32
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
    entries = device.num_program_cache_entries()
    hog = _l1_hog_leaving(device, 240 * 1024)
    try:
        # The smaller plan is a new program, so it cannot reuse the full plan's cache entry.
        _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
        # Auto routes to the codegen program it just compiled; native would compile a new one.
        _assert_bits(expected, ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)
    # With the L1 free again the full plan fits, so the call hits the full plan's entry.
    _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
    assert device.num_program_cache_entries() == entries + 1


def test_reshape_codegen_lcm_shrinks_write_batch_under_l1_pressure(device):
    # Three 96 -> 192 fp32 chunks on one core. The full plan takes 144 KiB: 12 in and mid tiles and a 24-tile output CB
    # for 8-tile write batches. With 120 KiB free only 2-tile batches fit, over a 12-tile output CB.
    in_shape, out_shape, dtype = [1, 1, 3 * 64, 96], [1, 1, 3 * 32, 192], ttnn.float32
    one_core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT)

    def run():
        out = _force_codegen(x, out_shape, memory_config=_DRAM, sub_core_grids=one_core)
        _assert_bits(expected, ttnn.to_torch(out), dtype)

    run()
    entries = device.num_program_cache_entries()
    hog = _l1_hog_leaving(device, 120 * 1024)
    try:
        run()
        assert device.num_program_cache_entries() == entries + 1
        # Auto routes to the smaller LCM program just compiled; native would compile a new one.
        out = ttnn.reshape(x, out_shape, memory_config=_DRAM, sub_core_grids=one_core)
        _assert_bits(expected, ttnn.to_torch(out), dtype)
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)
    run()
    assert device.num_program_cache_entries() == entries + 1


def test_reshape_codegen_falls_back_to_segment_map_when_no_tile_row_plan_fits_l1(device):
    # The same head split's smallest tile-row plan takes 173 KiB per core, so with 128 KiB free the program factory
    # builds the segment map instead: a new program, which auto takes as well.
    in_shape, out_shape, dtype = [1, 256, 4096], [1, 256, 32, 128], ttnn.float32
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
    entries = device.num_program_cache_entries()
    hog = _l1_hog_leaving(device, 128 * 1024)
    try:
        _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
        _assert_bits(expected, ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint16], ids=["bf16", "uint16"])
def test_reshape_codegen_lcm_16bit_every_bit_pattern(device, dtype):
    # Every 16-bit pattern twice, shuffled over tile positions: bf16 NaN payloads, Inf and subnormals included, which
    # a float conversion in unpack, DEST or pack would change.
    in_shape, out_shape = [1, 1, 2048, 64], [1, 1, 4096, 32]
    g = torch.Generator().manual_seed(0)
    patterns = torch.cat([torch.randperm(1 << 16, generator=g) for _ in range(2)]).reshape(in_shape)
    if dtype == ttnn.bfloat16:
        source = (patterns - (1 << 15)).to(torch.int16).view(torch.bfloat16)
    else:
        source = patterns.to(torch.int32)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
    entries = device.num_program_cache_entries()
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
    assert device.num_program_cache_entries() == entries, "auto did not take the LCM program"


# LCM cases on one core, so each runs several chunks through the same CBs.
_LCM_ONE_CORE = [
    # 96 -> 160: 15-tile chunks, compute tilizes 5 tiles at a time and the writer drains batches of 8. fit_lcm needs
    # depth >= 2 * 8 + 5 - 1 = 20 and rounds it up to lcm(5, 8) = 40; 8 chunks put 120 tiles through it, three passes.
    # Rounding to 8 (24) would split a tilize write and rounding to 5 (20) a writer batch at the wrap.
    ("wrap", [1, 1, 1280, 96], [1, 1, 768, 160], ttnn.float32),
    ("wrap_bf16", [1, 1, 1280, 96], [1, 1, 768, 160], ttnn.bfloat16),
    # 256 -> 128: 8 input tiles per row exceed the 4 fp32 tiles DEST holds, so each row untilizes in two blocks; 4
    # chunks of 8 tiles.
    ("multi_block", [1, 1, 128, 256], [1, 1, 256, 128], ttnn.float32),
    # 512 -> 256 in 16-bit: 16 input tiles per row exceed the 8 a 16-bit DEST holds; 8 chunks of 16 tiles.
    ("multi_block_uint16", [1, 1, 256, 512], [1, 1, 512, 256], ttnn.uint16),
]


@pytest.mark.parametrize("case,in_shape,out_shape,dtype", _LCM_ONE_CORE, ids=[c[0] for c in _LCM_ONE_CORE])
def test_reshape_codegen_lcm_multi_chunk_one_core(device, case, in_shape, out_shape, dtype):
    one_core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    out = _force_codegen(x, out_shape, memory_config=_DRAM, sub_core_grids=one_core)
    _assert_bits(expected, ttnn.to_torch(out), dtype)
    entries = device.num_program_cache_entries()
    out = ttnn.reshape(x, out_shape, memory_config=_DRAM, sub_core_grids=one_core)
    _assert_bits(expected, ttnn.to_torch(out), dtype)
    assert device.num_program_cache_entries() == entries, "auto did not take the LCM program"


def test_reshape_codegen_lcm_falls_back_to_segment_map_when_no_plan_fits_l1(device):
    # A 96 -> 128 width change chunks lcm = 384 datums: 12 input and 12 output tiles, so the smallest LCM plan takes
    # 28 fp32 tiles (112 KiB) per core, a 4-tile output CB written one tile at a time. 140 twelve-tile chunks against
    # 1680 native output tiles, so LCM wins by the 5x margin with L1 free; with 96 KiB free the program factory builds the
    # segment map instead, a new program that auto takes as well.
    in_shape, out_shape, dtype = [1, 1, 140 * 128, 96], [1, 1, 140 * 96, 128], ttnn.float32
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.TILE_LAYOUT, _DRAM)
    _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
    entries = device.num_program_cache_entries()
    _assert_bits(expected, ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
    assert device.num_program_cache_entries() == entries, "auto did not take the LCM program"
    hog = _l1_hog_leaving(device, 96 * 1024)
    try:
        _assert_bits(expected, ttnn.to_torch(_force_codegen(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
        _assert_bits(expected, ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)


_RM_ABOVE_NATIVE_FLOOR = [
    # Merging 4 B sticks into 30004 B ones takes two 30 KB CB pages in the stick program and a window region of over
    # 64 KiB in the slab program, while native's single kernel needs about 30 KB.
    ("merge_30004", lambda n: ([60008, 1], [8, 7501]), ttnn.float32),
    # 6 B sticks do not divide 8 KiB ones, so only the slab program applies: a slab of up to 4 KiB spans one window
    # per 6 B source stick, over 54 KiB per core, while native needs under 9 KiB.
    ("slab_6_to_8192", lambda n: ([n * 4096, 3], [n * 3, 4096]), ttnn.bfloat16),
]


@pytest.mark.parametrize("case,shapes,dtype", _RM_ABOVE_NATIVE_FLOOR, ids=[c[0] for c in _RM_ABOVE_NATIVE_FLOOR])
def test_reshape_codegen_rm_routes_native_when_no_program_fits_l1(device, expect_error, case, shapes, dtype):
    # The smallest row-major program needs more L1 than native's, so auto runs native and keeps running with 48 KiB
    # free, while the forced entry refuses.
    grid = device.compute_with_storage_grid_size()
    in_shape, out_shape = shapes(grid.x * grid.y)
    source = _make(in_shape, dtype)
    expected = source.reshape(out_shape)
    x = _to_device(device, source, dtype, ttnn.ROW_MAJOR_LAYOUT, _DRAM)
    hog = _l1_hog_leaving(device, 48 * 1024)
    try:
        # Native's program hash leaves out its staging ring depth, so a program cached with more L1 free would not fit.
        device.clear_program_cache()
        _assert_bits(expected, ttnn.to_torch(_force_native(x, out_shape, memory_config=_DRAM)), dtype)
        entries = device.num_program_cache_entries()
        _assert_bits(expected, ttnn.to_torch(ttnn.reshape(x, out_shape, memory_config=_DRAM)), dtype)
        assert device.num_program_cache_entries() == entries, "auto did not run native"
        with expect_error(RuntimeError, "no row-major program fits"):
            _force_codegen(x, out_shape, memory_config=_DRAM)
    finally:
        ttnn.deallocate(hog)


def test_reshape_codegen_rm_ring_within_cb_page_limit(device):
    # Splitting 4096 16 B sticks into 2 B ones on one core wants a 65,536-page ring of 16 B pages, one more than the
    # 16-bit CB page counters hold, though 1 MiB fits L1; the plan must shrink the ring instead.
    in_shape, out_shape, dtype = [4096, 8], [4096, 8, 1], ttnn.bfloat16
    source = _make(in_shape, dtype)
    x = _to_device(device, source, dtype, ttnn.ROW_MAJOR_LAYOUT, _DRAM)
    one_core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
    out = _force_codegen(x, out_shape, memory_config=_DRAM, sub_core_grids=one_core)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), dtype)


_OUT_OF_SCOPE = [
    ("bfloat8_b", [1, 1, 64, 128], [1, 1, 128, 64], ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
]


@pytest.mark.parametrize("case,in_shape,out_shape,dtype,layout", _OUT_OF_SCOPE, ids=[c[0] for c in _OUT_OF_SCOPE])
def test_forced_codegen_refuses_out_of_scope_case(device, expect_error, case, in_shape, out_shape, dtype, layout):
    # The forced leg is compared against native, so outside its scope it must fail rather than fall back.
    x = ttnn.from_torch(torch.rand(in_shape), dtype=dtype, layout=layout, device=device)
    with expect_error(RuntimeError, "outside the codegen scope"):
        _force_codegen(x, out_shape)


# (id, in shape, out shape). Each output pads its tiles: a rank-one output pads the height from 1 to 32.
_PAD_VALUE_CASES = [
    ("rank1", [32, 32], [1024]),
    ("rank2_h50", [50, 64], [100, 32]),
]


@pytest.mark.parametrize("case,in_shape,out_shape", _PAD_VALUE_CASES, ids=[c[0] for c in _PAD_VALUE_CASES])
def test_explicit_pad_value_on_padded_output_runs_native(device, expect_error, case, in_shape, out_shape):
    # Codegen zeroes tile padding, so a call that asks native to fill it must not reach codegen. Native's fill
    # rewrites NaN payloads and subnormals in edge tiles, so the data holds plain finite values only.
    pad_value = 7.0
    torch.manual_seed(0)
    source = torch.randn(in_shape, dtype=torch.bfloat16)
    x = _to_device(device, source, ttnn.bfloat16, ttnn.TILE_LAYOUT, _DRAM)
    with expect_error(RuntimeError, "explicit pad_value on a padded tile output"):
        _force_codegen(x, out_shape, memory_config=_DRAM, pad_value=pad_value)
    out = ttnn.reshape(x, out_shape, memory_config=_DRAM, pad_value=pad_value)
    _assert_bits(source.reshape(out_shape), ttnn.to_torch(out), ttnn.bfloat16)
    # The inner two dims' tile padding is what native fills; a rank-one output is one row of a [32, W] tile row.
    h, w = ([1] + out_shape)[-2:]
    padded = out.cpu().to_torch_with_padded_shape()
    padded = padded.reshape(-1, padded.shape[-2], padded.shape[-1])
    in_padding = torch.ones(padded.shape[-2:], dtype=torch.bool)
    in_padding[:h, :w] = False
    assert in_padding.any()
    assert (padded[:, in_padding] == pad_value).all()


# Row-major splits of fewer input pages than cores, where one input page feeds several cores: non-aligned and coalesced
# output sticks, several input pages, and an odd number of pieces per page.
_FEW_PAGE_SPLITS = [
    ("one_page_to_column", [1, 4096], [4096, 1], ttnn.bfloat16),
    ("one_page_to_column_fp32", [1, 4096], [4096, 1], ttnn.float32),
    ("batched_nonaligned", [4, 1024], [4096, 1], ttnn.bfloat16),
    ("odd_piece_count", [3, 990], [495, 6], ttnn.bfloat16),
    ("one_output_stick_per_piece", [1, 4096], [8, 512], ttnn.bfloat16),
    ("coalesced", [1, 4096], [128, 32], ttnn.bfloat16),
    ("coalesced_batched", [2, 3, 2048], [6, 64, 32], ttnn.float32),
]


def _rm_cores(x, out_shape, out_mem=_DRAM):
    """Cores the row-major stick program runs on, read from the launch plan in the captured operation arguments."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        ttnn.reshape(x, out_shape, memory_config=out_mem)
    finally:
        graph = ttnn.graph.end_graph_capture()
    # WorkCounts(units, num_cores, units_group1, units_group2); the stick plan's split is the only one in the plan.
    counts = set(re.findall(r"WorkCounts\((\d+), (\d+), \d+, \d+\)", str(graph)))
    assert len(counts) == 1, f"expected one row-major work split, found {counts}"
    return int(counts.pop()[1])


@pytest.mark.parametrize("mem", [_DRAM, _L1], ids=["dram", "l1"])
@pytest.mark.parametrize("case,in_shape,out_shape,dtype", _FEW_PAGE_SPLITS, ids=[c[0] for c in _FEW_PAGE_SPLITS])
def test_reshape_codegen_rm_few_input_pages(device, case, in_shape, out_shape, dtype, mem):
    _check_bit_exact(device, in_shape, out_shape, dtype, ttnn.ROW_MAJOR_LAYOUT, mem, mem)
    grid = device.compute_with_storage_grid_size()
    pages = math.prod(in_shape[:-1])
    x = _to_device(device, _make(in_shape, dtype), dtype, ttnn.ROW_MAJOR_LAYOUT, mem)
    cores = _rm_cores(x, out_shape)
    assert pages < cores <= grid.x * grid.y, f"{pages} input pages ran on {cores} cores"


def test_reshape_codegen_rm_few_input_pages_dram_to_l1(device):
    # 16 B output sticks are coalesced in L1 but finer than the DRAM read alignment (64 B on Blackhole, 32 B
    # on Wormhole), which bounds the pieces of the 1 KiB page.
    in_shape, out_shape = [1, 512], [64, 8]
    _check_bit_exact(device, in_shape, out_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, _DRAM, _L1)
    x = _to_device(device, _make(in_shape, ttnn.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, _DRAM)
    assert 1 < _rm_cores(x, out_shape, _L1) <= 1024 // 32


def test_reshape_codegen_rm_two_output_sticks_per_page_stays_on_one_core(device):
    x = _to_device(device, _make([1, 64], ttnn.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, _DRAM)
    assert _rm_cores(x, [2, 32]) == 1


@pytest.mark.parametrize("case,in_shape,out_shape,dtype", _FEW_PAGE_SPLITS, ids=[c[0] for c in _FEW_PAGE_SPLITS])
def test_reshape_codegen_rm_few_input_pages_cache_hit(device, case, in_shape, out_shape, dtype):
    _check_cache_hit_new_addresses(device, in_shape, out_shape, dtype, ttnn.ROW_MAJOR_LAYOUT)


@pytest.mark.parametrize(
    "in_shape,out_shape", [(c[2], c[1]) for c in _FEW_PAGE_SPLITS], ids=[c[0] for c in _FEW_PAGE_SPLITS]
)
def test_reshape_codegen_rm_few_output_pages(device, in_shape, out_shape):
    _check_bit_exact(device, in_shape, out_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, _DRAM, _DRAM)
