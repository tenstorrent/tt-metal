# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_cumsum: torch.cumsum (op="sum") / torch.cumprod (op="prod") along any dim, as one fused device program.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared inline; the
entry point calls validate() first. INVALID is not declared here (it lives in the golden feature_spec.py, empty).

Phase 0 builds regime `stream_rows` (op_design.md -> Blocking Model): op "sum", float32 x into a float32 result, the
scan along the last dim. Refinement 1 adds non-aligned x (and rank 1, as one row of (1, W)): x's padding never reaches a
result, and the output's padding is zeroed in DEST by selection on edge tiles. Refinement 2 adds the scan down tile
columns (dim_kind second_last, regime `stream_columns`) and over an earlier dim (dim_kind outer, regime
`stream_outer`, an elementwise compensated scan over whole tiles). Refinement 3 (perf) splits a last-dim row of tiles
over K cores when the rows under-fill the grid (regime `row_split_exchange`: local scans, a gather + multicast of the
chunks' compensated totals, an offset add). Refinement 4 adds bfloat16 x and bfloat16 results in every regime: bfloat16
x enters the fp32 DEST exactly (through srcA), every sum accumulates in float32 (a float32 result with the compensated
carry), a bfloat16 result is rounded once, ties to even, on the SFPU before the pack, and float32 x into a bfloat16
result (dtype="bfloat16") rounds x to bfloat16 first, as torch converts first. Refinement 5 adds int32 (every integer
src, held in int32) and bool (0 / 1 held in bfloat16) x and integer results (int64 / int32 held in int32, int16 / int8 /
uint8 wrapped to their width) in every regime: integer scans are exact wrapping 32-bit adds on the SFPU, and x is
converted first (int -> float rounds to nearest even, float -> int truncates toward zero, bool is 0 / 1). Refinement 6
(perf) adds regime `row0_compact` to the row split for x with one valid row per tile (H == 1, >= 32 W tiles, 32-bit
holders): only row 0 of each tile is read, 32 tiles' row 0 compacted into one tile, and the output's zero padding is
streamed while the scan runs. Refinement 7 adds op "prod" (torch.cumprod) for every dtype / result pair in every regime:
the same schedules with x for + and 1 for 0, a compute variant of its own; a float product is a plain float32 running
product (no compensation), an integer one an exact wrapping low-32 multiply, bool's a running AND (0 / 1 products).
One ttnn.generic_op dispatch per call; no other ttnn op is called.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_cumsum_program_descriptor import create_program_descriptor


# ---------------------------------------------------------------------------
# Contract tables (copied verbatim from the prompt where it says so)
# ---------------------------------------------------------------------------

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
OUT_CLASS = {
    "float32": "float32",
    "bfloat16": "bfloat16",
    "int64": "int32",
    "int32": "int32",
    "int16": "int32",
    "int8": "int32",
    "uint8": "int32",
}

OPS = ("sum", "prod")

# x's holder per src (torch-tt on ttnn, _store.TO_TTNN).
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
# The result dtype's holder.
HOLDER_OF_RESULT = {
    "float32": ttnn.float32,
    "bfloat16": ttnn.bfloat16,
    "int64": ttnn.int32,
    "int32": ttnn.int32,
    "int16": ttnn.int32,
    "int8": ttnn.int32,
    "uint8": ttnn.int32,
}
# src None: x's holder names its own src.
_HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}


def result_dtype(src, dtype):
    """torch's result dtype: dtype= when given, else int64 for bool and integer src, else src."""
    if dtype is not None:
        return dtype
    return src if src in ("float32", "bfloat16") else "int64"


def _canonical_dim(shape, dim):
    """dim as an index into shape, torch's rule: -rank <= dim < rank."""
    rank = len(shape)
    if not -rank <= dim < rank:
        raise ValueError(f"aten_cumsum: dim {dim} out of range for a rank-{rank} x")
    return dim % rank


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the prompt)
# ---------------------------------------------------------------------------


def tag_dim_kind(inputs, axes):
    """last | second_last | outer: where the scan runs in x's tiles."""
    shape, dim = inputs
    d = _canonical_dim(shape, dim)
    if d == len(shape) - 1:
        return "last"
    return "second_last" if d == len(shape) - 2 else "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    shape, _ = inputs
    h = shape[-2] if len(shape) > 1 else 1
    return "tile_aligned" if shape[-1] % TILE == 0 and h % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {"dim_kind": tag_dim_kind, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0 + Refinement 1 (non_aligned) + Refinement 2 (second_last: stream_columns, outer:
#    stream_outer) + Refinement 4 (bfloat16 x and results, every pair with float32) + Refinement 5 (int32 and bool x,
#    integer results; every (dtype, out_dtype) pair) + Refinement 7 (op "prod" on all of it): SUPPORTED == TARGET
# ---------------------------------------------------------------------------

SUPPORTED = {
    "op": ["sum", "prod"],
    "dtype": ["float32", "bfloat16", "int32", "bool"],
    "out_dtype": ["float32", "bfloat16", "int32"],
    "layout": [ttnn.TILE_LAYOUT],
    "dim_kind": ["last", "second_last", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 3b. PROPERTIES
# ---------------------------------------------------------------------------

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _check_contract(x, dim, op, src, dtype, memory_config):
    """Contract violations: ValueError naming the op (never NotImplementedError). Returns (src_name, result_name)."""
    if op not in OPS:
        raise ValueError(f"aten_cumsum: op must be one of {OPS}, got {op!r}")
    if src is not None:
        if src not in HOLDER:
            raise ValueError(f"aten_cumsum: src must be one of {tuple(HOLDER)}, got {src!r}")
        if x.dtype != HOLDER[src]:
            raise ValueError(f"aten_cumsum: x of dtype {x.dtype} is not the holder of src {src!r} ({HOLDER[src]})")
        src_name = src
    else:
        if x.dtype not in _HOLDER_NAME:
            raise ValueError(f"aten_cumsum: x dtype {x.dtype} is not a holder (float32, bfloat16, int32)")
        src_name = _HOLDER_NAME[x.dtype]
    if dtype is not None and dtype not in OUT_CLASS:
        raise ValueError(f"aten_cumsum: dtype must be one of {tuple(OUT_CLASS)}, got {dtype!r}")
    shape = tuple(x.shape)
    if len(shape) == 0:
        raise ValueError("aten_cumsum: x must have rank >= 1")
    if any(int(s) == 0 for s in shape):
        raise ValueError(f"aten_cumsum: x has a dim of size 0 (shape {list(shape)})")
    _canonical_dim(shape, dim)
    if x.is_sharded():
        raise ValueError("aten_cumsum: sharded x is not supported (interleaved DRAM or L1 only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_cumsum: memory_config must be interleaved (DRAM or L1), not sharded")
    return src_name, result_dtype(src_name, dtype)


def validate(x, dim, *, op="sum", src=None, dtype=None, memory_config=None):
    """Contract (ValueError), then the registry gate: SUPPORTED per axis, then EXCLUSIONS per cell."""
    src_name, result_name = _check_contract(x, dim, op, src, dtype, memory_config)

    axes = {
        "op": op,
        "dtype": DTYPE_CLASS[src_name],
        "out_dtype": OUT_CLASS[result_name],
        "layout": x.layout,
    }
    inputs = (tuple(x.shape), dim)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_cumsum: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_cumsum: unsupported combination (refinement candidate): {exc}")

    return axes, result_name


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_cumsum(
    x: ttnn.Tensor,
    dim: int,
    *,
    op: str = "sum",
    src: str = None,
    dtype: str = None,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """Inclusive scan of x along dim: torch.cumsum (op="sum") or torch.cumprod (op="prod"), torch's dtype= semantics.

    One native program per call (reader + compute + writer). Returns a new tensor of x's shape in the result dtype's
    holder, TILE layout, placed by memory_config (interleaved; default DRAM).
    """
    axes, result_name = validate(x, dim, op=op, src=src, dtype=dtype, memory_config=memory_config)

    device = x.device()
    output_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    # allocate_tensor_on_device takes positional args only; always a new buffer.
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)),
        HOLDER_OF_RESULT[result_name],
        ttnn.TILE_LAYOUT,
        device,
        output_memory_config,
    )

    program_descriptor = create_program_descriptor(
        x, out, dim_kind=axes["dim_kind"], dim=_canonical_dim(tuple(x.shape), dim), result=result_name, op=op
    )
    # Output tensor last.
    return ttnn.generic_op([x, out], program_descriptor)
