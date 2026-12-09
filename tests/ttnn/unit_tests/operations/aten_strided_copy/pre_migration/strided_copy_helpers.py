# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs, reference and checks of the aten_strided_copy pre-migration suite.

Independent of the operation's package: the reference is torch.as_strided over the flat storage, made contiguous;
inputs are seeded random bit patterns (a misplaced element shows as a bit difference) with src's tile padding poisoned
(NaN for the float types, -2^30 for int32), so a kernel that copies src's padding into the output fails visibly.
"""

from __future__ import annotations

import math

import torch
import ttnn

TILE = 32
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}
BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int32: torch.int32}
WIDTH = {ttnn.bfloat16: 16, ttnn.float32: 32, ttnn.int32: 32}
POISON = {ttnn.bfloat16: float("nan"), ttnn.float32: float("nan"), ttnn.int32: -(2.0**30)}
DTYPE_IDS = {ttnn.bfloat16: "bf16", ttnn.float32: "f32", ttnn.int32: "i32"}


def torch_view(src_shape, view):
    """(src_shape, size, stride, storage_offset) of `view` applied to a contiguous tensor of src_shape (metadata only)."""
    v = view(torch.empty(src_shape, device="meta"))
    return tuple(src_shape), tuple(v.shape), tuple(v.stride()), v.storage_offset()


# name -> (src_shape, size, stride, storage_offset). The comment gives the view kind / alignment the op's support
# contract tags it with, and the planner branch it reaches through the public callable.
VIEWS = {
    # --- rows ---
    # one tile, identity: tile_copy on a single core
    "tiny_identity": torch_view((32, 32), lambda x: x),
    # rows / tile_aligned, partial tiles in both dims (46 x 50): tile_copy, src padding poisoned
    "identity_unaligned": torch_view((2, 46, 50), lambda x: x),
    # Llama prefill head split: rows / tile_aligned, tile_copy over several cores
    "llama_head_split": torch_view((1, 128, 2048), lambda q: q.view(1, 128, 16, 128).transpose(1, 2)),
    # the same at 2048 tokens and 32 heads: 8192 output tiles, more than 32 per core on any grid, so every core runs
    # several blocks and the last block is partial
    "llama_prefill_big": torch_view((1, 2048, 4096), lambda q: q.view(1, 2048, 32, 128).transpose(1, 2)),
    # Llama decode: one valid row per output tile (rows / tile_aligned): the one-row path
    "llama_head_split_decode": torch_view((1, 1, 2048), lambda q: q.view(1, 1, 16, 128).transpose(1, 2)),
    # Qwen3 prefill head split: rows / h_non_aligned, a head split row shuffle
    "qwen3_head_split": torch_view((1, 128, 16, 128), lambda q: q.transpose(1, 2)),
    # the same at 40 tokens (not a multiple of 16): the partial last row block, shared staging
    "qwen3_head_split_t40": torch_view((1, 40, 16, 128), lambda q: q.transpose(1, 2)),
    # head merge before o_proj: rows / h_non_aligned, 512 output tiles
    "head_merge": torch_view((1, 16, 128, 128), lambda o: o.transpose(1, 2)),
    # Qwen3 decode: rows / h_non_aligned, one valid row per output tile
    "qwen3_head_split_decode": torch_view((1, 1, 16, 128), lambda q: q.transpose(1, 2)),
    # rank 8 (the upper rank limit), a permutation of whole tiles: rows / tile_aligned
    "rank8": torch_view((2, 2, 2, 2, 2, 2, 32, 64), lambda x: x.transpose(0, 5)),
    # a 1-D flattening of a storage whose rows end mid-tile: rows / w_non_aligned, element gather on a rank-1 output
    "flat_1d": torch_view((2, 46, 50), lambda x: x.reshape(-1)),
    # head dim 80 (Phi-2): rows / w_non_aligned, runs that start at a 16-element (face) shift
    "head_split_dim80": torch_view((1, 15, 2560), lambda q: q.view(1, 15, 32, 80).transpose(1, 2)),
    # --- slice ---
    # rotate_half's second half: slice / tile_aligned (an offset of 64 elements), tile_copy
    "rotary_half_hi": torch_view((1, 16, 128, 128), lambda x: x[..., 64:]),
    # its first half in decode: slice / tile_aligned, one valid row per output tile
    "rotary_half_lo_decode": torch_view((1, 16, 1, 128), lambda x: x[..., :64]),
    # the last token of a 15-token prefill: slice / h_non_aligned, a row picked mid-tile
    "last_token": torch_view((1, 15, 1024), lambda h: h[:, -1]),
    # the last 50 storage elements as a 1-D view: the view ends exactly at the last storage element (slice /
    # h_non_aligned, rank 1)
    "last_elem": torch_view((2, 46, 50), lambda x: x.reshape(-1)[-50:]),
    # a window of rows starting mid-tile (rows 8..39): slice / h_non_aligned, a row gather that is not a head shuffle
    "row_window": torch_view((1, 64, 128), lambda x: x[:, 8:40]),
    # every third row: slice / h_non_aligned
    "row_step": torch_view((1, 96, 64), lambda x: x[:, ::3]),
    # repeat_kv over the first 46 slots: a narrowed expand (slice / tile_aligned) with a stride-0 dim: the repeat path
    "kv_window_repeat": torch_view((1, 8, 64, 128), lambda k: k[:, :, None, :46].expand(1, 8, 2, 46, 128)),
    # columns 16 on: slice / w_non_aligned, a face-granular (16-element) shift
    "cols_from_16": torch_view((1, 16, 32, 128), lambda x: x[..., 16:]),
    # columns 3 on: slice / w_non_aligned, an odd shift (element segments)
    "cols_from_3": torch_view((1, 64, 128), lambda x: x[..., 3:]),
    # columns 16 on, then a stride-0 dim: slice / w_non_aligned with a repeat
    "cols16_repeat": torch_view((1, 2, 32, 128), lambda x: x[:, :, None, :, 16:].expand(1, 2, 2, 32, 112)),
    # one element, the last of the storage (size 1 everywhere, the largest legal offset): slice / w_non_aligned
    "single_elem": torch_view((2, 46, 50), lambda x: x[1, 45, 49:50]),
    # --- expand ---
    # repeat_kv, 2 query heads per KV head: expand / tile_aligned, the repeat path
    "repeat_kv": torch_view((1, 8, 64, 128), lambda k: k[:, :, None].expand(1, 8, 2, 64, 128)),
    # 4 query heads per KV head
    "repeat_kv_gqa4": torch_view((1, 2, 32, 64), lambda k: k[:, :, None].expand(1, 2, 4, 32, 64)),
    # a bias row repeated over 64 rows: expand / h_non_aligned, a row repeated inside a tile
    "bias_rows": torch_view((1, 128), lambda b: b.expand(64, 128)),
    # --- transpose ---
    # K^T: transpose / tile_aligned, whole tiles transposed
    "k_transpose": torch_view((1, 8, 64, 128), lambda k: k.transpose(-2, -1)),
    # K^T over the first 46 slots: partial output tiles
    "k_transpose_46": torch_view((1, 8, 64, 128), lambda k: k[:, :, :46].transpose(-2, -1)),
    # K^T over slots 8..39, a window that starts mid-tile: transpose / h_non_aligned
    "k_transpose_window": torch_view((1, 8, 64, 128), lambda k: k[:, :, 8:40].transpose(-2, -1)),
    # K^T of an expanded K: transpose / tile_aligned with a stride-0 dim (the repeat walk before the transpose)
    "kt_repeat": torch_view((1, 2, 64, 128), lambda k: k[:, :, None].expand(1, 2, 2, 64, 128).transpose(-2, -1)),
    # a head split, then transposed: transpose / h_non_aligned over non-consecutive source rows
    "qk_t_head_split": torch_view((1, 64, 16, 128), lambda q: q.transpose(1, 2).transpose(-2, -1)),
    # columns 16 on, transposed: transpose / w_non_aligned
    "kt_cols_from_16": torch_view((1, 2, 64, 128), lambda x: x[..., 16:].transpose(-2, -1)),
    # a plain 2-D x.t() of a 96 x 64 storage
    "transpose_2d": torch_view((96, 64), lambda x: x.t()),
    # --- general ---
    # every other column: general / w_non_aligned
    "step_cols": torch_view((64, 128), lambda x: x[:, ::2]),
    # channels last to channels first: general
    "nhwc_to_nchw": torch_view((1, 8, 8, 64), lambda x: x.permute(0, 3, 1, 2)),
    # an expanded last dim (stride 0 along the row): general
    "expand_last": torch_view((64, 1), lambda x: x.expand(64, 32)),
    # one element broadcast over a 3-D output, every stride 0, offset 6: general
    "all_zero_strides": torch_view((4, 4), lambda x: x[1:2, 2:3].expand(3, 40, 50)),
}


def make_storage(shape, dtype, seed=0):
    """A contiguous storage of `shape` in dtype's torch twin: seeded random bit patterns. bfloat16 / float32: every
    finite pattern (both signs, subnormals, -0.0; an all-ones exponent is turned finite, so no NaN or inf); int32: the
    full range."""
    g = torch.Generator().manual_seed(seed)
    width = WIDTH[dtype]
    bits = torch.randint(0, 1 << width, (math.prod(shape),), generator=g, dtype=torch.int64)
    if dtype != ttnn.int32:
        mantissa = 7 if dtype == ttnn.bfloat16 else 23
        top = (bits >> mantissa) & 0xFF == 0xFF
        bits = torch.where(top, bits ^ (1 << mantissa), bits)
    bits = torch.where(bits >= 1 << (width - 1), bits - (1 << width), bits)
    return bits.to(torch.int16 if width == 16 else torch.int32).view(TORCH_DTYPE[dtype]).reshape(shape)


def to_device(storage, device, dtype, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """storage on the device, its tile padding filled with POISON (host-side tilize: every bit kept)."""
    return ttnn.from_torch(
        storage,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        pad_value=POISON[dtype],
        preserve_nan_values=True,
    )


def reference(storage, size, stride, storage_offset=0):
    """torch's own materialization of the view: as_strided over the flat storage, then contiguous."""
    return torch.as_strided(storage.reshape(-1), list(size), list(stride), storage_offset).contiguous()


def view_inputs(name, dtype, device, *, seed=0, memory_config=None):
    """(storage, src, size, stride, storage_offset) of VIEWS[name]."""
    src_shape, size, stride, offset = VIEWS[name]
    storage = make_storage(src_shape, dtype, seed=seed)
    return storage, to_device(storage, device, dtype, memory_config), list(size), list(stride), offset


def as_bits(t):
    return t.contiguous().view(BITS[t.dtype])


def padded_host(t):
    """t read back with its tile padding."""
    return t.cpu().to_torch_with_padded_shape()


def assert_bits_equal(actual, expected, what="output"):
    assert actual.dtype == expected.dtype, f"{what}: readback dtype {actual.dtype}, expected {expected.dtype}"
    assert list(actual.shape) == list(expected.shape), f"{what}: shape {list(actual.shape)} != {list(expected.shape)}"
    got, want = as_bits(actual), as_bits(expected)
    wrong = got != want
    if bool(wrong.any()):
        first = tuple(int(i) for i in torch.nonzero(wrong)[0])
        raise AssertionError(
            f"{what}: {int(wrong.sum())} of {wrong.numel()} elements differ in their bits; first at {first}: "
            f"got {actual[first].item()} expected {expected[first].item()}"
        )


def _round_up(n):
    return -(-n // TILE) * TILE


def assert_view_output(out, expected, *, dtype, device, memory_config=None):
    """The op's output contract: one device tensor of shape `size`, src's dtype, TILE (32 x 32 tiles), the requested
    interleaved memory config (DRAM by default), every element bit-equal to torch's, and zeros in its tile padding."""
    assert isinstance(out, ttnn.Tensor), f"expected one ttnn.Tensor, got {type(out).__name__}"
    assert list(out.shape) == list(expected.shape), f"shape {list(out.shape)} != {list(expected.shape)}"
    assert out.dtype == dtype, f"dtype {out.dtype} != {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout} is not TILE"
    assert tuple(out.tile.tile_shape) == (TILE, TILE), f"tile shape {tuple(out.tile.tile_shape)}"
    assert out.storage_type() == ttnn.StorageType.DEVICE, "the output must be a device tensor"
    assert out.device().id() == device.id(), "the output must live on src's device"
    want_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    assert out.memory_config() == want_mc, f"memory config {out.memory_config()} != {want_mc}"
    assert_bits_equal(ttnn.to_torch(out), expected)

    padded = padded_host(out)
    logical = [1] + list(expected.shape) if expected.dim() == 1 else list(expected.shape)
    want_padded = logical[:-2] + [_round_up(logical[-2]), _round_up(logical[-1])]
    assert list(padded.shape)[-2:] == want_padded[-2:], f"padded shape {list(padded.shape)} vs {want_padded}"
    assert padded.numel() == math.prod(want_padded), f"padded shape {list(padded.shape)} vs {want_padded}"
    padded = padded.reshape(want_padded)
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    assert_bits_equal(padded[inside].reshape(expected.shape), expected, "output (padded readback)")
    padding = padded[~inside]
    nonzero = padding != 0  # NaN != 0 too
    assert not bool(nonzero.any()), (
        f"{int(nonzero.sum())} of {padding.numel()} elements of the output's tile padding are not zero, "
        f"e.g. {padding[nonzero][0].item()}"
    )
