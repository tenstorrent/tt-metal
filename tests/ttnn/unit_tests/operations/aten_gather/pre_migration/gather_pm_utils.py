# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference, input builders and exact checks for the aten_gather pre-migration suite.

Nothing here imports the operation: the reference is torch's own gather / index_select / embedding on the CPU, and
every comparison is on bits (aten_gather moves data: no precision to lose). Inputs are uploaded with poisoned tile
padding (x: NaN, int32 -2^30; index: x.size(dim) - 1, a valid entry the logical index never holds at that position),
so a kernel that reads either padding shows up in the output.
"""

from __future__ import annotations

import math

import torch
import ttnn

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int32: torch.int32}
POISON = {ttnn.bfloat16: float("nan"), ttnn.float32: float("nan"), ttnn.int32: -(2.0**30)}
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


# --------------------------------------------------------------------------- shapes


def norm_dim(dim, rank):
    return dim + rank if dim < 0 else dim


def index_size(mode, x_shape, dim):
    """x.size(dim): every valid index entry is in [0, index_size)."""
    return x_shape[0] if mode == "embedding" else x_shape[norm_dim(dim, len(x_shape))]


def out_shape(mode, x_shape, dim, index_shape):
    if mode == "embedding":
        return tuple(index_shape) + (x_shape[-1],)
    if mode == "index_select":
        d = norm_dim(dim, len(x_shape))
        return tuple(x_shape[:d]) + (index_shape[0],) + tuple(x_shape[d + 1 :])
    return tuple(index_shape)


# --------------------------------------------------------------------------- reference


def reference(x, dim, index, mode):
    """torch on the CPU: x in its dtype's torch twin, index int32 holding int64 entries."""
    idx = index.to(torch.int64)
    if mode == "gather":
        return torch.gather(x, dim, idx)
    if mode == "index_select":
        return torch.index_select(x, dim, idx)
    if mode == "embedding":
        return torch.nn.functional.embedding(idx, x)
    raise ValueError(f"mode {mode!r}")


# --------------------------------------------------------------------------- inputs


def random_values(shape, dtype, seed=0):
    """Seeded random finite bit patterns of dtype (every exponent, both signs, subnormals, -0.0; int32's full range):
    almost every misplaced element is a visible bit difference."""
    g = torch.Generator().manual_seed(seed)
    n = math.prod(shape)
    if dtype == ttnn.bfloat16:
        bits = torch.randint(-(1 << 15), 1 << 15, (n,), generator=g, dtype=torch.int16)
        top = (bits >> 7) & 0xFF == 0xFF
        bits = torch.where(top, bits ^ (1 << 7), bits)
    else:
        bits = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64).to(torch.int32)
        if dtype == ttnn.float32:
            top = (bits >> 23) & 0xFF == 0xFF
            bits = torch.where(top, bits ^ (1 << 23), bits)
    return bits.view(TORCH_DTYPE[dtype]).reshape(shape)


def make_index(mode, x_shape, dim, index_shape, pattern="random", seed=1):
    """A seeded int32 index of index_shape with entries in [0, x.size(dim)).

    random: uniform with repeats; perm: every line along the gather dim a permutation of range(x.size(dim)) (its
    length must equal x.size(dim)); distinct: distinct entries along the line in random order; a list: those entries
    tiled over the index in row-major order."""
    size = index_size(mode, x_shape, dim)
    shape = tuple(index_shape)
    n = math.prod(shape)
    if isinstance(pattern, (list, tuple)):
        flat = torch.tensor(pattern, dtype=torch.int64)
        return flat.repeat(n // flat.numel() + 1)[:n].reshape(shape).to(torch.int32)
    g = torch.Generator().manual_seed(seed)
    if pattern == "random":
        return torch.randint(0, size, shape, generator=g, dtype=torch.int64).to(torch.int32)
    d = norm_dim(dim, len(shape)) if mode == "gather" else len(shape) - 1
    k = shape[d]
    if pattern in ("perm", "distinct"):
        if k > size or (pattern == "perm" and k != size):
            raise ValueError(f"{pattern}: {k} entries along dim from {size}")
        moved = shape[:d] + shape[d + 1 :] + (size,)
        lines = torch.argsort(torch.rand(moved, generator=g), dim=-1)[..., :k]
        return lines.movedim(-1, d).contiguous().to(torch.int32)
    raise ValueError(f"index pattern {pattern!r}")


def upload_x(x, device, dtype, *, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """x on device, interleaved, its tile padding poisoned."""
    pad = {"pad_value": POISON[dtype]} if layout == ttnn.TILE_LAYOUT else {}
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or DRAM,
        preserve_nan_values=True,
        **pad,
    )


def upload_index(index, device, size, *, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """index (int32) on device, its tile padding filled with size - 1 (valid, but never at a padded position)."""
    pad = {"pad_value": float(size - 1)} if layout == ttnn.TILE_LAYOUT else {}
    return ttnn.from_torch(
        index, dtype=ttnn.int32, layout=layout, device=device, memory_config=memory_config or DRAM, **pad
    )


# --------------------------------------------------------------------------- checks


def _bits(t):
    return t.contiguous().view(_BITS[t.dtype])


def same_bits(actual, expected, dtype):
    """Elementwise: equal bits; a bfloat16 NaN only has to stay a NaN (float32 NaN keeps its payload)."""
    same = _bits(actual) == _bits(expected)
    if dtype == ttnn.bfloat16:
        same = same | (torch.isnan(actual) & torch.isnan(expected))
    return same


def padding_of(out, shape):
    """Every element of out's padded readback outside the logical shape (a 1-D tensor is one row of a 2-D one)."""
    padded = out.cpu().to_torch_with_padded_shape()
    logical = [1] + list(shape) if len(shape) == 1 else list(shape)
    if len(shape) == 1 and padded.dim() == 1:
        padded = padded.reshape([1] + list(padded.shape))
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, s) for s in logical)] = True
    return padded[~inside]


def check_metadata(out, shape, dtype, memory_config=None):
    """The output's contract: a device ttnn.Tensor of the mode's shape, x's dtype, TILE, the requested interleaved
    memory config (DRAM by default)."""
    assert isinstance(out, ttnn.Tensor), f"expected a ttnn.Tensor, got {type(out).__name__}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must be on device"
    assert list(out.shape) == list(shape), f"shape {list(out.shape)} != {list(shape)}"
    assert out.dtype == dtype, f"dtype {out.dtype} != {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout} != TILE"
    want = memory_config or DRAM
    got = out.memory_config()
    assert got.buffer_type == want.buffer_type, f"buffer type {got.buffer_type} != {want.buffer_type}"
    assert got.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"memory layout {got.memory_layout}"
    assert not out.is_sharded()


def check_exact(out, expected, dtype, *, memory_config=None, mask=None):
    """Metadata, then every element's bits against the CPU reference (only where mask is True when a mask is given),
    then zeros in every element of the output's tile padding."""
    check_metadata(out, expected.shape, dtype, memory_config)
    actual = ttnn.to_torch(out)
    assert actual.dtype == expected.dtype, f"readback dtype {actual.dtype} != {expected.dtype}"
    actual = actual.reshape(expected.shape)
    same = same_bits(actual, expected, dtype)
    if mask is not None:
        same = same | ~mask
    if not bool(same.all()):
        wrong = torch.nonzero(~same)
        first = tuple(int(i) for i in wrong[0])
        raise AssertionError(
            f"{wrong.shape[0]} of {same.numel()} elements differ in their bits; first at {first}: "
            f"got {actual[first].item()!r} expected {expected[first].item()!r}"
        )
    padding = padding_of(out, list(expected.shape))
    nonzero = padding != 0  # NaN != 0 too; -0.0 counts as zero
    assert not bool(nonzero.any()), (
        f"{int(nonzero.sum())} of {padding.numel()} tile-padding elements are not zero, e.g. "
        f"{padding[nonzero][:4].tolist()}"
    )


def check_unchanged(t, original, dtype):
    """t (an input of the call) still holds original's bits."""
    back = ttnn.to_torch(t).reshape(original.shape)
    assert bool(same_bits(back, original, dtype).all()), "the call changed one of its inputs"
