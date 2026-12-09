# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Refinement 8: the call forms of ttnn's test_reshape_codegen.py tests that fail with gen_reshape switched in for
# ttnn.reshape. Their failing assertions count program-cache entries around native's own ReshapeCodegen program, or
# ask for a view of a larger DRAM buffer (see changelog.md, Refinement 8). This file pins the part of each test g6
# can honour: bit-exact output, ONE program-cache entry per g6 program (a repeat call, on the same or on new
# addresses, adds none), and that sub_core_grids keeps its entry stable too.

import pytest
import torch

import ttnn
from ttnn.operations.gen_reshape import gen_reshape

_DRAM = ttnn.DRAM_MEMORY_CONFIG
_SUB = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6))])
_ONE = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
_TORCH = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int64,
    ttnn.uint16: torch.int32,
}
_RANGE = {ttnn.int32: (-(1 << 31), (1 << 31) - 1), ttnn.uint32: (0, (1 << 32) - 1), ttnn.uint16: (0, (1 << 16) - 1)}

T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
# (id, in shape, out shape, dtype, layout, sub_core_grids): one per distinct form of the 39 failing ttnn tests.
_FORMS = [
    ("lcm_16bit", [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.uint16, T, None),
    ("lcm_batched_bf16", [2, 3, 64, 64], [2, 3, 128, 32], ttnn.bfloat16, T, None),
    ("lcm_batched_uint32", [2, 3, 64, 64], [2, 3, 128, 32], ttnn.uint32, T, None),
    ("lcm_chunk_spans_batches", [144, 32, 64], [3072, 96], ttnn.float32, T, None),
    ("lcm_outer_change", [4, 32, 64], [2, 128, 32], ttnn.float32, T, None),
    ("lcm_96_to_128", [1, 1, 140 * 128, 96], [1, 1, 140 * 96, 128], ttnn.float32, T, None),
    ("lcm_wrap_one_core", [1, 1, 1280, 96], [1, 1, 768, 160], ttnn.float32, T, _ONE),
    ("lcm_multi_block_uint16_one_core", [1, 1, 256, 512], [1, 1, 512, 256], ttnn.uint16, T, _ONE),
    ("lcm_write_batch_one_core", [1, 1, 3 * 64, 96], [1, 1, 3 * 32, 192], ttnn.float32, T, _ONE),
    ("rm_merge_piece_128", [512, 64], [256, 128], ttnn.bfloat16, R, None),
    ("rm_split_piece_256", [256, 256], [512, 128], ttnn.bfloat16, R, None),
    ("tile_head_merge", [1, 512, 4, 256], [1, 512, 1024], ttnn.bfloat16, T, None),
    ("tile_width_96_192", [1, 1, 64, 96], [1, 1, 32, 192], ttnn.float32, T, None),
    ("tile_unaligned_width", [1, 1, 32, 100], [1, 1, 100, 32], ttnn.bfloat16, T, None),
    ("sub_tile_rows", [1, 64, 1024], [1, 64, 8, 128], ttnn.bfloat16, T, _SUB),
    ("sub_tile_mapped_sliced", [1, 1, 4, 1000], [1, 1, 125, 32], ttnn.bfloat16, T, _SUB),
    ("sub_rm_split", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, R, _SUB),
]


def _make(shape, dtype, seed):
    torch.manual_seed(seed)
    if dtype in _RANGE:
        low, high = _RANGE[dtype]
        return torch.randint(low, high, shape, dtype=torch.int64).to(_TORCH[dtype])
    return torch.randn(shape, dtype=torch.float32).to(_TORCH[dtype])


def _assert_bits(expected, out):
    actual = ttnn.to_torch(out).reshape(expected.shape)
    if expected.dtype in (torch.bfloat16, torch.float32):
        bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
        assert torch.equal(expected.contiguous().view(bits), actual.to(expected.dtype).contiguous().view(bits))
    else:
        assert torch.equal(expected.to(torch.int64), actual.to(torch.int64))


@pytest.mark.parametrize("case,in_shape,out_shape,dtype,layout,grid", _FORMS, ids=[f[0] for f in _FORMS])
def test_codegen_form_one_cache_entry(device, case, in_shape, out_shape, dtype, layout, grid):
    kw = {"memory_config": _DRAM}
    if grid is not None:
        kw["sub_core_grids"] = grid
    src = _make(in_shape, dtype, 0)
    x = ttnn.from_torch(src, dtype=dtype, layout=layout, device=device, memory_config=_DRAM)
    first = gen_reshape(x, out_shape, **kw)
    _assert_bits(src.reshape(out_shape), first)
    entries = device.num_program_cache_entries()
    # Same input again, then a new input on new addresses (the first input and output stay allocated).
    _assert_bits(src.reshape(out_shape), gen_reshape(x, out_shape, **kw))
    other = _make(in_shape, dtype, 1)
    y = ttnn.from_torch(other, dtype=dtype, layout=layout, device=device, memory_config=_DRAM)
    second = gen_reshape(y, out_shape, **kw)
    assert second.buffer_address() != first.buffer_address()
    _assert_bits(other.reshape(out_shape), second)
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize(
    "big_shape,view_shape,out_shape,dtype",
    [
        ([1, 128, 1024], [1, 64, 1024], [1, 64, 8, 128], ttnn.bfloat16),
        ([2, 128, 1024], [2, 64, 1024], [2, 64, 8, 128], ttnn.bfloat16),
        ([1, 1, 4096, 64], [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32),
    ],
    ids=["b1", "b2", "lcm_fp32"],
)
def test_shrink_then_reshape_values(device, big_shape, view_shape, out_shape, dtype):
    # ttnn's test_reshape_codegen_view_on_larger_buffer: since Refinement 9 the shrink is native's view on the larger
    # buffer (Refinement 8: a copy); the reshape of that view must read only its pages.
    src = _make(big_shape, dtype, 0)
    x = ttnn.from_torch(src, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_DRAM)
    shrunk = gen_reshape(x, ttnn.Shape(view_shape))
    assert list(shrunk.shape) == view_shape
    assert shrunk.buffer_address() == x.buffer_address()
    device.clear_program_cache()
    out = gen_reshape(shrunk, out_shape, memory_config=_DRAM)
    _assert_bits(src.flatten()[: torch.Size(view_shape).numel()].reshape(out_shape), out)
