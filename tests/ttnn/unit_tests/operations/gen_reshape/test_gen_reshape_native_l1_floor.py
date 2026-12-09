# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Refinement 12: gen_reshape runs with as little free L1 as ttnn's own reshape runs with.

The bisection of ttnn's test_reshape_codegen_runs_at_native_l1_floor: an L1 hog leaves `free` bytes per bank, the
smallest `free` at which native's reshape still runs is found, and gen_reshape must run bit-exact there. Before the
refinement every form failed ("one atom needs more than 0 B": free L1 less a 16 KiB margin); the row-major form also
needs the one-mover plan (two movers' one-atom buffers are 1152 B, native's floor is 832 B)."""

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

_DRAM = ttnn.DRAM_MEMORY_CONFIG
_L1 = ttnn.L1_MEMORY_CONFIG
_HOG_PAGE_BYTES = 16
_native = getattr(ttnn._ttnn.operations.data_movement, "reshape_force_native", ttnn.reshape)

FORMS = [
    ("tile_rows_bf16", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ("mapped_fp32", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("lcm_fp32", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ("rm_arbitrary_bf16", [64, 97], [97, 64], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
]
CEILING = 32 * 1024


def _source(shape, dtype):
    torch.manual_seed(0)
    return torch.rand(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


def _hog_leaving(device, free_bytes_per_bank):
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    pages_per_bank = (view.largest_contiguous_bytes_free_per_bank - free_bytes_per_bank) // _HOG_PAGE_BYTES
    if pages_per_bank <= 0:
        pytest.skip("L1 already has less free space than the test needs")
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((pages_per_bank * view.num_banks, _HOG_PAGE_BYTES // 2)),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        _L1,
    )


def _native_runs_with(device, x, out_shape, free):
    hog = _hog_leaving(device, free)
    try:
        device.clear_program_cache()  # native's program hash omits the L1-dependent ring depth
        ttnn.deallocate(_native(x, out_shape, memory_config=_DRAM))
        return True
    except RuntimeError as error:
        if "clash with L1 buffers" not in str(error) and "does not fit in L1" not in str(error):
            raise
        return False
    finally:
        ttnn.deallocate(hog)


def _assert_bits(expected, got):
    assert got.shape == expected.shape
    assert torch.equal(got.to(expected.dtype), expected)


@pytest.mark.parametrize("case,in_shape,out_shape,dtype,layout", FORMS, ids=[f[0] for f in FORMS])
def test_runs_at_native_l1_floor(device, case, in_shape, out_shape, dtype, layout):
    source = _source(in_shape, dtype)
    x = ttnn.from_torch(source, dtype=dtype, layout=layout, device=device)
    assert _native_runs_with(device, x, out_shape, CEILING), f"native does not run with {CEILING} B free"
    low, high = 0, CEILING
    while high - low > _HOG_PAGE_BYTES:
        middle = (low + high) // 2 // _HOG_PAGE_BYTES * _HOG_PAGE_BYTES
        if _native_runs_with(device, x, out_shape, middle):
            high = middle
        else:
            low = middle
    hog = _hog_leaving(device, high)
    try:
        out = gen_reshape(x, out_shape, memory_config=_DRAM)
        _assert_bits(source.reshape(out_shape), ttnn.to_torch(out))
    finally:
        ttnn.deallocate(hog)


def test_free_l1_is_the_room_below_the_lowest_buffer(device):
    """A small L1 buffer at the bottom with a large hole freed above it: the CBs grow from the allocator base, so the
    room is the free block at the base, not the largest free block (which over-reported ~1.4 MiB here)."""
    in_shape, out_shape = [1, 1, 512, 2048], [1, 1, 2048, 512]
    source = _source(in_shape, ttnn.bfloat16)
    x = ttnn.from_torch(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    upper = _hog_leaving(device, 8 * 1024)
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    lower = ttnn.allocate_tensor_on_device(  # 4 KiB per bank right under `upper`
        ttnn.Shape((view.num_banks * 4096 // _HOG_PAGE_BYTES, _HOG_PAGE_BYTES // 2)),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        _L1,
    )
    ttnn.deallocate(upper)
    try:
        out = gen_reshape(x, out_shape, memory_config=_DRAM)
        _assert_bits(source.reshape(out_shape), ttnn.to_torch(out))
    finally:
        ttnn.deallocate(lower)


def test_l1_output_counted_before_the_plan(device):
    """An L1 output is allocated before L1 is measured: its pages are not counted as room for the CBs."""
    in_shape, out_shape = [1, 256, 4096], [1, 256, 32, 128]
    source = _source(in_shape, ttnn.bfloat16)
    x = ttnn.from_torch(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    out_tiles_per_bank = -(-(256 * 32 * 128 // 1024) // view.num_banks)
    hog = _hog_leaving(device, out_tiles_per_bank * 2048 + 4096)
    try:
        out = gen_reshape(x, out_shape, memory_config=_L1)
        _assert_bits(source.reshape(out_shape), ttnn.to_torch(out))
        ttnn.deallocate(out)
    finally:
        ttnn.deallocate(hog)
