# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_chunk — the ttnn.chunk op, chunk(x, chunks, dim), as one device program.

Answers every call ttnn.chunk answers, with the same result (values, shape, padded shape,
dtype, layout, memory config, number and order of outputs), and raises the same kind of error
where ttnn.chunk raises:
  P >= 2: one program (regime page_route / row_split / tile_shift / seg, see the program
          descriptor) writes the P new pieces; returns them as a list. Any P: up to MAX_PIECES
          piece addresses travel as common runtime args, above that per core (windowed).
          ROW_MAJOR rows too long to stage whole stream in chunks (regime seg); an ND-only
          sharded x gets stock's per-dim re-derived ND shard spec for its pieces.
  P == 1: returns [input_tensor] itself — no program, no allocation.
  dim == -(rank + 1): ttnn.chunk answers with views of x itself (P = number of chunks of the
          last dim); so does this op — no program.
  N_d == 0: [] (as ttnn.chunk); any other zero-volume shape: P empty pieces, no program.
"""

from __future__ import annotations

import math
import operator

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_chunk_program_descriptor import (
    REGIME_PAGE_ROUTE,
    REGIME_ROW_SPLIT,
    REGIME_TILE_SHIFT,
    build_program,
    canonical_dim,
    geometry,
    plan_chunk,
    plan_work,
    shift_geometry,
    split_params,
)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs = (scenario,), scenario in the form of
#    eval/golden_tests/g6_chunk/axes.py:scenario_of
#    {"shape", "dtype", "layout", "memory", "chunks", "dim"}
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    name = str(inputs[0]["dtype"]).lower()
    return getattr(ttnn, name, name)


def tag_layout(inputs, axes):
    name = str(inputs[0]["layout"]).upper()
    if name.startswith("TILE"):
        return ttnn.TILE_LAYOUT
    if name.startswith("ROW_MAJOR"):
        return ttnn.ROW_MAJOR_LAYOUT
    return name


def tag_memory_config(inputs, axes):
    # "DRAM/INTERLEAVED" -> "dram_interleaved", "L1/HEIGHT_SHARDED" -> "l1_height_sharded"
    return str(inputs[0]["memory"]).lower().replace("/", "_")


def tag_alignment(inputs, axes):
    scenario = inputs[0]
    shape = list(scenario["shape"])
    r = len(shape)
    d = scenario["dim"] % r if r else 0
    if not r or shape[d] == 0:
        return "tile_aligned"
    S, P, _ = split_params(shape[d], scenario["chunks"])
    if P == 1 or (r > 1 and d < r - 2) or S % 32 == 0:
        return "tile_aligned"
    return "w_non_aligned" if d == r - 1 else "h_non_aligned"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "memory_config": tag_memory_config,
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

# Every dtype / layout / placement ttnn.chunk takes (Refinement 2). The cells where ttnn.chunk
# itself fails (a cut inside a tile of a bfloat4_b / uint8 / sharded TILE tensor) are not
# refusals of this op: it raises the same RuntimeError ttnn.chunk raises (plan_chunk).
_SHARDED = [f"{buf}_{lay}_sharded" for buf in ("l1", "dram") for lay in ("height", "width", "block", "nd")]
SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.int32,
        ttnn.uint32,
        ttnn.uint16,
        ttnn.uint8,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["dram_interleaved", "l1_interleaved"] + _SHARDED,
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


class ChunkArgumentTypeError(TypeError, ValueError):
    """ttnn.chunk rejects a non-int / negative chunks or a non-int dim at its binding (TypeError)."""


class ChunkRuntimeError(RuntimeError, ValueError):
    """ttnn.chunk fails the call at run time (TT_FATAL -> RuntimeError)."""


def _as_index(value, what, non_negative=False):
    try:
        v = operator.index(value)
    except TypeError:
        raise ChunkArgumentTypeError(f"g6_chunk: {what} must be an int, got {value!r}") from None
    if non_negative and v < 0:
        raise ChunkArgumentTypeError(f"g6_chunk: {what} must be a non-negative int, got {value!r}")
    return v


def _name(value):
    name = getattr(value, "name", None) or str(value).split(".")[-1]
    return str(name)


def _scenario(input_tensor, chunks, dim):
    mc = input_tensor.memory_config()
    layout = _name(input_tensor.layout)
    return {
        "shape": [int(v) for v in input_tensor.shape],
        "dtype": _name(input_tensor.dtype).lower(),
        "layout": "TILE" if layout.startswith("TILE") else layout,
        "memory": f"{_name(mc.buffer_type)}/{_name(mc.memory_layout)}",
        "chunks": chunks,
        "dim": dim,
    }


def validate(input_tensor, chunks, dim=0):
    """Argument checks in ttnn.chunk's order and error kinds, then the registry gate.

    Returns (chunks, dim) as ints."""
    chunks = _as_index(chunks, "chunks", non_negative=True)
    dim = _as_index(dim, "dim")
    if chunks == 0:
        raise ChunkRuntimeError("g6_chunk: num_chunks > 0 failed (chunks = 0)")
    shape = [int(v) for v in input_tensor.shape]
    r = len(shape)
    if r == 0:
        raise ChunkRuntimeError("g6_chunk: a rank-0 tensor has no dim to chunk")
    if dim >= r or dim < -(r + 1):
        # dim == -(r + 1) is answered by ttnn.chunk (views of x); anything further out fails.
        raise ChunkRuntimeError(f"g6_chunk: dim {dim} out of range for rank {r}")
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ChunkRuntimeError("g6_chunk: is_device_tensor(input_tensor) failed (host tensor)")

    # Registry gate.
    d = canonical_dim(dim, r) % r
    scenario = _scenario(input_tensor, chunks, d)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_chunk: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_chunk: unsupported combination (refinement candidate): {exc}")
    return chunks, dim


# ---------------------------------------------------------------------------
# Plan report (BB-08)
# ---------------------------------------------------------------------------


def g6_chunk_plan(x_shape, chunks, dim, device, layout=ttnn.TILE_LAYOUT):
    r = len(x_shape)
    d = canonical_dim(dim, r)
    S, P, _ = split_params(int(x_shape[d]), chunks)
    if P == 1:
        return {"regime": "identity", "num_cores": 0, "core_pages_max": 0, "block_tiles": 0, "P": 1}
    if layout == ttnn.TILE_LAYOUT and not (d < r - 2 and r > 1) and S % 32 != 0:
        regime, total = REGIME_TILE_SHIFT, shift_geometry(x_shape, chunks, d)["total"]
    elif layout != ttnn.TILE_LAYOUT and d == r - 1:
        regime, total = REGIME_ROW_SPLIT, (math.prod(x_shape[:-1]) if r > 1 else 1)
    else:
        regime, total = REGIME_PAGE_ROUTE, geometry(x_shape, chunks, d, layout)["total_pages"]
    work = plan_work(total, device.compute_with_storage_grid_size())
    return {
        "regime": regime,
        "num_cores": work["num_cores"],
        "core_pages_max": work["core_pages_max"],
        "block_tiles": work["block_tiles"],
        "P": P,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PROGRAM_CACHE = {}


def g6_chunk(input_tensor: ttnn.Tensor, chunks: int, dim: int = 0) -> list:
    chunks, dim = validate(input_tensor, chunks, dim)

    shape = [int(v) for v in input_tensor.shape]
    r = len(shape)
    if dim == -(r + 1):
        # ttnn.chunk: views of x itself, as many as chunks of the last dim. No program.
        if shape[-1] == 0:
            return []
        _, P, _ = split_params(shape[-1], chunks)
        return [input_tensor] * P

    d = canonical_dim(dim, r)
    if shape[d] == 0:
        return []
    S, P, _ = split_params(shape[d], chunks)
    if P == 1:
        return [input_tensor]
    plan = plan_chunk(input_tensor, chunks, d)
    device = input_tensor.device()
    layout = input_tensor.layout
    pieces = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(piece_shape), piece_dtype, layout, device, piece_mem)
        for piece_shape, piece_dtype, piece_mem in plan["pieces"]
    ]
    if math.prod(shape) == 0:
        return pieces  # zero-volume pieces: nothing to copy, no program

    key = (
        tuple(shape),
        input_tensor.dtype,
        layout,
        str(input_tensor.memory_config()),
        plan["regime"],
        S,
        d,
        P,
        device.id(),
    )
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build_program(input_tensor, pieces, chunks, d, plan=plan)
        _PROGRAM_CACHE[key] = program

    # One dispatch; generic_op's return value (the last io tensor) is not the result.
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces
