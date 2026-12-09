# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_reduce: PyTorch's reductions as one fused TTNN program per call.

The operation is the native C++ ttnn.aten_reduce (ttnn/cpp/ttnn/operations/aten_reduce), which plans the program,
checks this support contract and refuses inputs outside it with the same exceptions (ValueError for inputs torch or
the contract rejects, ttnn.operations._op_contract.UnsupportedAxisValue for a layout outside SUPPORTED). This file
keeps the contract tables (INPUT_TAGGERS / SUPPORTED / EXCLUSIONS), validate() for checking a call without
dispatching it, select_cores_per_row (the regime selection the C++ planner implements) and the public entry point.

Returns one tensor, or (values, indices) for max / min (indices int32: torch's int64 in its holder).
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

TILE = 32
DTYPE_CLASS = {
    "float32": "float32",
    "bfloat16": "bfloat16",
    "bool": "bool",
    "int64": "int32",
    "int32": "int32",
    "int16": "int32",
    "int8": "int32",
    "uint8": "int32",
}


def _canonical_dims(shape, dims):
    """The reduced dims as sorted indices into shape, torch's rule: None is every dim; -rank <= d < rank, once."""
    rank = len(shape)
    if dims is None:
        return tuple(range(rank))
    if len(dims) == 0:
        raise ValueError("aten_reduce: dims is empty (the caller resolves torch's dim=[])")
    for d in dims:
        if not -rank <= d < rank:
            raise ValueError(f"aten_reduce: dim {d} out of range for a rank-{rank} x")
    out = tuple(sorted({d % rank for d in dims}))
    if len(out) != len(dims):
        raise ValueError(f"aten_reduce: dims {tuple(dims)} name a dim twice")
    return out


def tag_dim_kind(inputs, axes):
    """last | second_last | last_two | outer | mixed: which of x's dims the reduction runs over."""
    shape, dims = inputs
    rank = len(shape)
    red = set(_canonical_dims(shape, dims))
    inner = red & {rank - 1, rank - 2}
    if red == inner:
        if inner == {rank - 1}:
            return "last"
        return "second_last" if inner == {rank - 2} else "last_two"
    return "outer" if not inner else "mixed"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    shape, _ = inputs
    h = shape[-2] if len(shape) > 1 else 1
    return "tile_aligned" if shape[-1] % TILE == 0 and h % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {"dim_kind": tag_dim_kind, "alignment": tag_alignment}

SUPPORTED = {
    "op": ["sum", "mean", "prod", "amax", "amin", "max", "min", "argmax", "argmin", "all", "any"],
    "dtype": ["float32", "bfloat16", "int32", "bool"],
    "layout": [ttnn.TILE_LAYOUT],
    "keepdim": [True, False],
    "dim_kind": ["last", "second_last", "last_two", "outer", "mixed"],
    "alignment": ["tile_aligned", "non_aligned"],
}

EXCLUSIONS = []

OPS = ("sum", "mean", "prod", "amax", "amin", "max", "min", "argmax", "argmin", "all", "any")
SRC_NAMES = ("float32", "bfloat16", "bool", "int64", "int32", "int16", "int8", "uint8")
_INTEGER_SRCS = ("int64", "int32", "int16", "int8", "uint8")
HOLDER = {
    "float32": ttnn.float32,
    "bfloat16": ttnn.bfloat16,
    "bool": ttnn.bfloat16,
    "int64": ttnn.int32,
    "int32": ttnn.int32,
    "int16": ttnn.int32,
    "int8": ttnn.int32,
    "uint8": ttnn.int32,
}


def _holder_name(dtype):
    """x's holder dtype as its src name (float32 / bfloat16 / int32), or None for any other dtype."""
    for name, holder in (("float32", ttnn.float32), ("bfloat16", ttnn.bfloat16), ("int32", ttnn.int32)):
        if dtype == holder:
            return name
    return None


def _dims_tuple(dims):
    """dims as the taggers take them: a tuple of ints, or None (every dim). An int d is (d,)."""
    if dims is None:
        return None
    if isinstance(dims, int):
        return (dims,)
    return tuple(int(d) for d in dims)


# The regime selection's knobs (the C++ planner holds the same values).
COMBINE_WEIGHT = 1.0
MAX_CORES_PER_ROW = 64


def select_cores_per_row(
    tile_rows: int, w_tiles: int, num_cores: int, *, combine_weight: float = COMBINE_WEIGHT, fold_cores: int = None
) -> int:
    """G, the cores sharing one tile row: 1 (row split) when the tile rows alone fill at least half the grid; else
    round(sqrt(Wt / COMBINE_WEIGHT)) clamped to Wt, P // T and MAX_CORES_PER_ROW. With fold_cores (the last-dim
    variant), G inside that regime is min(round(sqrt(Wt / combine_weight)), ceil(fold_cores / T)), same clamps, >= 2."""
    if 2 * tile_rows > num_cores:
        return 1
    g = int(math.sqrt(w_tiles / COMBINE_WEIGHT) + 0.5)
    g = min(g, w_tiles, num_cores // tile_rows, MAX_CORES_PER_ROW)
    if g < 2:
        return 1
    if fold_cores is not None:
        g = int(math.sqrt(w_tiles / combine_weight) + 0.5)
        g = min(g, -(-fold_cores // tile_rows), w_tiles, num_cores // tile_rows, MAX_CORES_PER_ROW)
        g = max(g, 2)
    return g


def validate(x, dims, *, op, keepdim=False, src=None, memory_config=None):
    """Contract checks (ValueError), then SUPPORTED, then EXCLUSIONS; the C++ op makes the same checks in this order."""
    if op not in OPS:
        raise ValueError(f"aten_reduce: op {op!r} is not one of {OPS}")
    if src is not None and src not in SRC_NAMES:
        raise ValueError(f"aten_reduce: src {src!r} is not one of {SRC_NAMES}")
    holder_name = _holder_name(x.dtype)
    if src is None:
        if holder_name is None:
            raise ValueError(f"aten_reduce: x dtype {x.dtype} is not a holder (float32, bfloat16, int32)")
    elif x.dtype != HOLDER[src]:
        raise ValueError(f"aten_reduce: x dtype {x.dtype} is not src {src}'s holder {HOLDER[src]}")
    shape = tuple(int(d) for d in x.shape)
    if len(shape) == 0:
        raise ValueError("aten_reduce: x is rank 0 (pass a 0-dim tensor as shape [1])")
    if any(d == 0 for d in shape):
        raise ValueError(f"aten_reduce: x shape {shape} has a dim of size 0")
    dims_t = _dims_tuple(dims)
    red = _canonical_dims(shape, dims_t)
    if op in ("max", "min") and (dims_t is None or len(red) != 1):
        raise ValueError(f"aten_reduce: {op} takes exactly one dim (values and indices), got {dims}")
    if op in ("argmax", "argmin") and dims_t is not None and len(red) > 1:
        raise ValueError(f"aten_reduce: {op} takes one dim or None, got {dims}")
    src_name = src if src is not None else holder_name
    if op == "mean" and (src_name == "bool" or src_name in _INTEGER_SRCS):
        raise ValueError(f"aten_reduce: mean of a {src_name} x is undefined (torch raises)")
    if op in ("argmax", "argmin") and src_name == "bool":
        raise ValueError(f"aten_reduce: {op} of a bool x is undefined (torch raises)")
    if x.memory_config().is_sharded():
        raise ValueError("aten_reduce: x must be interleaved, not sharded")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_reduce: memory_config must be interleaved, not sharded")

    axes = {"op": op, "dtype": DTYPE_CLASS[src_name], "layout": x.layout, "keepdim": bool(keepdim)}
    inputs = (shape, dims_t)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_reduce: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_reduce: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------------------------------------------------

aten_reduce = ttnn.aten_reduce
