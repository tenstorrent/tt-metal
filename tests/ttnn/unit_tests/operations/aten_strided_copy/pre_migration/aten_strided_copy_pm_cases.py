# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared views, inputs and the independent reference of the aten_strided_copy pre-migration suite.

Every view is a real torch view, recorded from a meta tensor as ``(src_shape, size, stride, storage_offset)``. The
reference is torch's own materialization, ``torch.as_strided(flat(storage), size, stride, offset).contiguous()``; the
check is bit for bit (bfloat16 compared as int16, float32 and int32 as int32), plus zeros in the output's tile padding,
plus an unchanged source. src's tile padding is poisoned (NaN, int32: -2^30) so a copy of it shows.

Pure torch/ttnn: nothing here imports the operation or its planner. The suite's conftest.py puts this directory on
sys.path (pytest runs with --import-mode=importlib, which does not).
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys

import torch
import ttnn

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG

TORCH_DTYPE = {BF16: torch.bfloat16, F32: torch.float32, I32: torch.int32}
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int32: torch.int32}
POISON = {BF16: float("nan"), F32: float("nan"), I32: -(2.0**30)}


def torch_view(src_shape, view):
    """(src_shape, size, stride, storage_offset) of `view` applied to a contiguous tensor of src_shape (meta: no data)."""
    v = view(torch.empty(src_shape, device="meta"))
    return tuple(src_shape), tuple(v.shape), tuple(v.stride()), int(v.storage_offset())


# name -> (src_shape, size, stride, storage_offset). The comment gives the view's kind / alignment (the op's taggers)
# and the planner branch the public entry reaches with it.
VIEWS = {
    # --- tile_copy: every output tile is one src tile ---
    "single_tile": torch_view((32, 32), lambda x: x),  # rows, tile_aligned; one tile: one core
    "llama_head_split": torch_view((1, 128, 2048), lambda q: q.view(1, 128, 16, 128).transpose(1, 2)),
    # 4096 output tiles: more than one 32-tile block per core, the last block partial
    "llama_head_split_2k": torch_view((1, 2048, 2048), lambda q: q.view(1, 2048, 16, 128).transpose(1, 2)),
    "identity_unaligned": torch_view((2, 46, 50), lambda x: x),  # partial tiles in both dims, src padding poisoned
    "rank1_slice": torch_view((4096,), lambda x: x[64:1064]),  # rank-1 output, 1000 elements: partial last tile
    # rank 8 (the contract's upper limit): two dims swapped above the tile matrices
    "rank8_permute": torch_view((2, 1, 1, 1, 1, 2, 32, 64), lambda x: x.permute(5, 1, 2, 3, 4, 0, 6, 7)),
    # a size-1 dim may carry any stride (it never moves): the identity with an arbitrary leading stride
    "size1_dim_odd_stride": torch_view((64, 128), lambda x: x.as_strided((1, 64, 128), (999_999, 128, 1), 0)),
    "rotary_half_hi_small": torch_view((1, 4, 64, 128), lambda x: x[..., 64:]),  # slice, tile_aligned (offset 64)
    "rotary_half_lo_small": torch_view((1, 4, 64, 128), lambda x: x[..., :64]),  # the same size/stride, offset 0
    # --- one valid row per output tile (the light row path) ---
    "llama_head_split_decode": torch_view((1, 1, 2048), lambda q: q.view(1, 1, 16, 128).transpose(1, 2)),
    "qwen3_head_split_decode": torch_view((1, 1, 16, 128), lambda q: q.transpose(1, 2)),  # rows, h_non_aligned
    "last_token": torch_view((1, 15, 1024), lambda h: h[:, -1]),  # slice, h_non_aligned: row 14 moves to row 0
    "token_3": torch_view((1, 15, 1024), lambda h: h[:, 3]),  # the same size/stride, another offset
    "repeat_kv_decode": torch_view((1, 8, 1, 128), lambda k: k[:, :, None].expand(1, 8, 2, 1, 128)),  # expand
    # --- head split / merge row gathers (the row shuffle) ---
    "qwen3_head_split": torch_view((1, 128, 16, 128), lambda q: q.transpose(1, 2)),  # rows, h_non_aligned
    "qwen3_head_split_t40": torch_view((1, 40, 16, 128), lambda q: q.transpose(1, 2)),  # partial last 16-row block
    "head_merge": torch_view((1, 16, 128, 128), lambda o: o.transpose(1, 2)),  # rows, h_non_aligned
    # --- row_gather proper: windows, repeated rows, overlaps ---
    "rows_window": torch_view((1, 96, 128), lambda x: x[:, 8:72]),  # slice, h_non_aligned: starts at src row 8
    "rows_window_16": torch_view((1, 96, 128), lambda x: x[:, 16:80]),  # the same size/stride, another offset
    "bias_rows": torch_view((1, 128), lambda b: b.expand(64, 128)),  # expand, h_non_aligned: row 0 repeated
    # overlapping windows 32 elements apart, the later ones crossing a src row end: slice, h_non_aligned
    "overlapping_windows": torch_view((2, 128), lambda x: x.as_strided((5, 64), (32, 1), 0)),
    # --- tile_copy_repeat: a stride-0 dim over whole tiles ---
    "repeat_kv": torch_view((1, 8, 64, 128), lambda k: k[:, :, None].expand(1, 8, 2, 64, 128)),
    "repeat_kv_gqa4": torch_view((1, 2, 32, 64), lambda k: k[:, :, None].expand(1, 2, 4, 32, 64)),
    "kv_window_repeat": torch_view((1, 8, 64, 128), lambda k: k[:, :, None, :46].expand(1, 8, 2, 46, 128)),  # slice
    # --- transposes (the last two dims swapped) ---
    "k_transpose": torch_view((1, 8, 64, 128), lambda k: k.transpose(-2, -1)),  # over tile_copy
    "k_transpose_46": torch_view((1, 8, 64, 128), lambda k: k[:, :, :46].transpose(-2, -1)),  # partial output tiles
    "k_transpose_window": torch_view((1, 8, 64, 128), lambda k: k[:, :, 8:40].transpose(-2, -1)),  # mid-tile window
    "k_transpose_window_12": torch_view((1, 8, 64, 128), lambda k: k[:, :, 12:44].transpose(-2, -1)),  # other offset
    # repeat_kv then K^T: a transpose over tile_copy_repeat
    "repeat_kv_transpose": torch_view(
        (1, 2, 64, 128), lambda k: k[:, :, None].expand(1, 2, 2, 64, 128).transpose(-2, -1)
    ),
    # a head split then K^T: a transpose over a row gather whose source rows are not consecutive
    "head_split_kt": torch_view((1, 64, 16, 64), lambda q: q.transpose(1, 2).transpose(-2, -1)),
    # K^T of columns 16..79: a transpose whose runs start mid-tile (element gather + transpose)
    "cols_from_16_transpose": torch_view((1, 2, 64, 128), lambda k: k[..., 16:80].transpose(-2, -1)),
    # --- element gathers: runs that start mid-tile, and general views ---
    "head_split_dim80": torch_view((1, 15, 2560), lambda q: q.view(1, 15, 32, 80).transpose(1, 2)),  # 16-element shift
    "cols_from_16": torch_view((1, 16, 32, 128), lambda x: x[..., 16:]),  # slice, w_non_aligned (face shift)
    "cols_from_5": torch_view((1, 2, 64, 128), lambda x: x[..., 5:]),  # slice, w_non_aligned (sub-face shift)
    "last_element": torch_view((64, 128), lambda x: x.reshape(-1)[-1:]),  # the storage's last element only
    "step_cols": torch_view((64, 128), lambda x: x[:, ::2]),  # general
    "nhwc_to_nchw": torch_view((1, 8, 8, 64), lambda x: x.permute(0, 3, 1, 2)),  # general
    "column_select": torch_view((64, 128), lambda x: x[:, 3]),  # general: a column read as a rank-1 row
}


def make_storage(shape, dtype, seed=0):
    """A contiguous storage of `shape` in dtype's torch twin. Floats: random finite bit patterns (every exponent, both
    signs, subnormals, -0.0); int32: distinct values (a scaled permutation), never the padding poison."""
    g = torch.Generator().manual_seed(1000 + seed)
    n = math.prod(shape)
    if dtype == I32:
        values = (torch.randperm(n, generator=g, dtype=torch.int64) + 1) * 509 - 2**30 + seed
        return values.to(torch.int32).reshape(shape)
    width, mantissa = (16, 7) if dtype == BF16 else (32, 23)
    bits = torch.randint(0, 1 << width, (n,), generator=g, dtype=torch.int64)
    top_exponent = (bits >> mantissa) & 0xFF == 0xFF
    bits = torch.where(top_exponent, bits ^ (1 << mantissa), bits)  # finite: exponent 0xFE instead of 0xFF
    bits = torch.where(bits >= 1 << (width - 1), bits - (1 << width), bits)
    return bits.to(torch.int16 if width == 16 else torch.int32).view(TORCH_DTYPE[dtype]).reshape(shape)


def to_src(storage, dtype, device, memory_config=DRAM):
    """The storage on the device as a TILE tensor, built on the host (every bit kept), tile padding poisoned."""
    return ttnn.from_torch(
        storage,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        pad_value=POISON[dtype],
        preserve_nan_values=True,
    )


def reference(storage, size, stride, storage_offset=0):
    """torch's own materialization of the view over the flat (row-major) storage."""
    return torch.as_strided(storage.reshape(-1), list(size), list(stride), storage_offset).contiguous()


def bits(t):
    return t.contiguous().view(_BITS[t.dtype])


def padded_snapshot(t):
    """Every element of a device tensor's tiles, padding included, as raw bits (a host readback, no device op)."""
    return bits(ttnn.from_device(t).to_torch_with_padded_shape()).clone()


def _padding(padded, shape):
    logical = [1] + list(shape) if len(shape) == 1 else list(shape)  # ttnn pads a 1-D tensor as one row of a 2-D one
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    return padded[~inside]


def assert_exact(out, expected, dtype, buffer_type=ttnn.BufferType.DRAM):
    """Shape, dtype, TILE layout, interleaved placement in `buffer_type`, every element's bits, zero tile padding."""
    assert isinstance(out, ttnn.Tensor), f"expected one ttnn.Tensor, got {type(out).__name__}"
    assert list(out.shape) == list(expected.shape), f"shape {list(out.shape)} != {list(expected.shape)}"
    assert out.dtype == dtype, f"dtype {out.dtype} != {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout} != TILE"
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output memory layout {mc.memory_layout}"
    assert mc.buffer_type == buffer_type, f"output buffer type {mc.buffer_type} != {buffer_type}"
    host = ttnn.from_device(out)
    actual = ttnn.to_torch(host)
    assert actual.dtype == expected.dtype, f"readback dtype {actual.dtype} != {expected.dtype}"
    wrong = bits(actual) != bits(expected)
    if bool(wrong.any()):
        first = tuple(int(i) for i in torch.nonzero(wrong)[0])
        raise AssertionError(
            f"{int(wrong.sum())} of {wrong.numel()} elements differ in their bits; first at {first}: "
            f"got {actual[first].item()} expected {expected[first].item()}"
        )
    padding = _padding(host.to_torch_with_padded_shape(), list(expected.shape))
    nonzero = padding != 0  # NaN != 0 too; -0.0 counts as zero (the golden check's rule)
    assert not bool(nonzero.any()), (
        f"{int(nonzero.sum())} of {padding.numel()} elements of the output's tile padding are not zero, "
        f"e.g. {padding[nonzero][0].item()}"
    )


def acceptance_route():
    """test_acceptance.py loaded as a module of its own (importlib mode gives test files no importable name): the
    driver's route selection and its ``aten_strided_copy_op`` fixture, for the suite's other files."""
    name = "aten_strided_copy_pre_migration_route"
    module = sys.modules.get(name)
    if module is None:
        path = pathlib.Path(__file__).with_name("test_acceptance.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module
