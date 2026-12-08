# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_compare — torch's eq / ne / lt / le / gt / ge / logical_and / logical_or / logical_xor on device tensors.

The result is torch's bool held as BFLOAT16 (1.0 = 0x3f80, 0.0 = 0x0000), bit for bit, in exactly one device program
per call (`ttnn.generic_op`). The comparison is done on the operands' 32-bit patterns with integer SFPU operations only
(no float arithmetic on values: subnormals stay numbers, +0 == -0, NaN unordered).

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(); the entry point calls
validate() first. INVALID lives in eval/golden_tests/aten_compare/feature_spec.py, never here.

Phase 0: the six comparisons of two BFLOAT16 tensors of one shape (leading ones aside), TILE, interleaved,
tile-aligned — the `tile_stream` regime over the full grid.
Refinement 1: either operand broadcast (batch / row / col / scalar), outer outputs (a row of one operand against a
column of the other) and partial tiles (non_aligned: zeros in the output's tile padding), all inside `tile_stream`.
Refinement 2: float32 and int32 comparisons (32-bit holders: own CB formats, UnpackToDestFp32, 32-bit DEST,
overflow-safe keys) and a Python number for b (converted here as torch converts a scalar; runtime args only, no CB).
Refinement 4: the logical ops (each operand's truth, x != 0 on its bits in its own holder; a number's from its converted
bits) and mixed-dtype promotion (the converting operand changed in the kernel on its own tiles: bfloat16 -> float32
exactly, int32 -> float32 rounded to nearest even, int32 -> bfloat16 through float32), in the same program.
"""

from __future__ import annotations

import math

import numpy as np
import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_compare_program_descriptor import create_program_descriptor

# ---------------------------------------------------------------------------
# Verbatim tagging code (op_design.md, Host contract)
# ---------------------------------------------------------------------------

TILE = 32
MAX_RANK = 5
HOLDER_NAME = {ttnn.bfloat16: "bfloat16", ttnn.float32: "float32", ttnn.int32: "int32"}


def is_number(v):
    """A Python number operand (bool, int, float), as opposed to a tensor."""
    return isinstance(v, (bool, int, float))


def promote(a, b):
    """The comparison's (dtype, promotion): dtype is the type it is done in, torch's type promotion over the
    holders (bool, held in BFLOAT16, counts as bfloat16; int64 and the narrow integers, held in INT32, as int32; an
    integer tensor against a float number compares in float32, torch's default dtype); promotion is "mixed" when a
    tensor operand converts to it, else "none" (a number is converted on the host)."""
    names = [HOLDER_NAME[a.dtype]] + ([] if is_number(b) else [HOLDER_NAME[b.dtype]])
    if "float32" in names:
        dtype = "float32"
    elif "bfloat16" in names:
        dtype = "bfloat16"
    elif isinstance(b, float):
        dtype = "float32"
    else:
        dtype = "int32"
    return dtype, "none" if all(n == dtype for n in names) else "mixed"


def broadcast_shape(*shapes):
    """torch's broadcast shape of the tensor operands' shapes (None, a Python number, is skipped). ValueError if
    they do not broadcast."""
    shapes = [tuple(s) for s in shapes if s is not None]
    rank = max(len(s) for s in shapes)
    out = []
    for i in range(rank):
        sizes = {s[i - rank + len(s)] for s in shapes if i - rank + len(s) >= 0} - {1}
        if len(sizes) > 1:
            raise ValueError(f"aten_compare: shapes {shapes} do not broadcast")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


def _last2(shape):
    """The last two dims; a rank-1 shape (W,) counts as (1, W)."""
    return tuple(shape[-2:]) if len(shape) > 1 else (1, shape[0])


def _kind(shape, out):
    """How an operand of `shape` reaches the output shape `out`: number, none, batch, scalar, row or col."""
    if shape is None:
        return "number"
    if (1,) * (len(out) - len(shape)) + tuple(shape) == tuple(out):
        return "none"
    s, o = _last2(shape), _last2(out)
    if s == o:
        return "batch"
    if s == (1, 1):
        return "scalar"
    return "row" if s[0] == 1 else "col"


def tag_a_bcast(inputs, axes):
    return _kind(inputs[0], broadcast_shape(*inputs))


def tag_b_bcast(inputs, axes):
    return _kind(inputs[1], broadcast_shape(*inputs))


def tag_output(inputs, axes):
    """operand_shape when a or b has the output's shape; outer when the output is larger than both."""
    return "operand_shape" if "none" in (axes["a_bcast"], axes["b_bcast"]) else "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when the output's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    h, w = _last2(broadcast_shape(*inputs))
    return "tile_aligned" if h % TILE == 0 and w % TILE == 0 else "non_aligned"


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------

INPUT_TAGGERS = {"a_bcast": tag_a_bcast, "b_bcast": tag_b_bcast, "output": tag_output, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0 + Refinement 1 (every broadcast kind of a tensor operand, outer outputs, partial tiles)
#    + Refinement 2 (float32 / int32 comparisons, a Python number for b) + Refinement 4 (the logical ops, mixed dtypes).
# ---------------------------------------------------------------------------

COMPARE_OPS = ["eq", "ne", "lt", "le", "gt", "ge"]
LOGICAL_OPS = ["logical_and", "logical_or", "logical_xor"]
OPS = COMPARE_OPS + LOGICAL_OPS

SUPPORTED = {
    "op": list(OPS),
    "dtype": ["bfloat16", "float32", "int32"],
    "promotion": ["none", "mixed"],
    "layout": [ttnn.TILE_LAYOUT],
    "a_bcast": ["none", "batch", "row", "col", "scalar"],
    "b_bcast": ["none", "batch", "row", "col", "scalar", "number"],
    "output": ["operand_shape", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _is_sharded(memory_config):
    return memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def _check_contract(a, b, op, memory_config):
    """Malformed calls: ValueError (never NotImplementedError, which tells torch-tt 'not supported yet')."""
    if not isinstance(op, str) or op not in OPS:
        raise ValueError(f"aten_compare: op must be one of {OPS}, got {op!r}")
    if not isinstance(a, ttnn.Tensor):
        raise ValueError(f"aten_compare: a must be a ttnn.Tensor, got {type(a).__name__}")
    if not (isinstance(b, ttnn.Tensor) or is_number(b)):
        raise ValueError(f"aten_compare: b must be a ttnn.Tensor or a bool / int / float, got {type(b).__name__}")
    tensors = [a] + ([] if is_number(b) else [b])
    for t in tensors:
        if t.dtype not in HOLDER_NAME:
            raise ValueError(f"aten_compare: operand dtype {t.dtype} is not a BFLOAT16 / FLOAT32 / INT32 holder")
        # A host-resident ttnn.Tensor would otherwise fail deep in output allocation / the descriptor (TypeError,
        # TT_FATAL) instead of with the contract's ValueError.
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError("aten_compare: tensor operands must be on device (got a host-resident ttnn.Tensor)")
    shapes = [tuple(t.shape) for t in tensors]
    for s in shapes:
        if not 1 <= len(s) <= MAX_RANK:
            raise ValueError(f"aten_compare: operand rank {len(s)} outside 1..{MAX_RANK}")
    out_shape = broadcast_shape(*shapes)  # ValueError when the shapes do not broadcast
    if len(out_shape) > MAX_RANK:
        raise ValueError(f"aten_compare: output rank {len(out_shape)} above {MAX_RANK}")
    if isinstance(b, int) and not isinstance(b, bool) and not _INT64_MIN <= b <= _INT64_MAX:
        raise ValueError(f"aten_compare: int number {b} outside int64's range")
    for t in tensors:
        if t.is_sharded():
            raise ValueError("aten_compare: sharded operands are not accepted (interleaved only)")
    if _is_sharded(memory_config):
        raise ValueError("aten_compare: a sharded output memory_config is not accepted (interleaved only)")


def validate(a, b, *, op, memory_config=None):
    """Contract ValueErrors first, then the registry gate (SUPPORTED per axis, then EXCLUSIONS)."""
    _check_contract(a, b, op, memory_config)

    dtype, promotion = promote(a, b)
    tensors = [a] + ([] if is_number(b) else [b])
    layout = ttnn.TILE_LAYOUT if all(t.layout == ttnn.TILE_LAYOUT for t in tensors) else ttnn.ROW_MAJOR_LAYOUT
    axes = {"op": op, "dtype": dtype, "promotion": promotion, "layout": layout}
    inputs = (tuple(a.shape), None if is_number(b) else tuple(b.shape))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_compare: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_compare: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Number conversion (op_design.md, "Number conversion"): a Python number b as torch converts a scalar to the
# comparison dtype, sent to the kernel as runtime words (bits, number_class) — never a CB, a define or a CT arg.
# ---------------------------------------------------------------------------

# number_class (must match aten_compare_compute.cpp NUMBER_*)
NUMBER_IN_RANGE = 0
NUMBER_ABOVE_ALL = 1  # an int past int32's top: greater than every int32 element
NUMBER_BELOW_ALL = 2  # an int past int32's bottom: less than every int32 element

_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


def _float32_bits_of_int(v):
    """An int's float32 bit pattern, rounded once to nearest even (C++'s int64 -> float, as torch converts an int
    scalar): exact integer arithmetic, no double rounding through float64."""
    if v == 0:
        return 0
    sign = 0x80000000 if v < 0 else 0
    m = abs(v)
    e = m.bit_length() - 1  # 2^e <= m < 2^(e+1)
    if e > 23:
        shift = e - 23
        q, r = m >> shift, m & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if r > half or (r == half and q & 1):
            q += 1
        if q == 1 << 24:  # rounded up to the next power of two
            q >>= 1
            e += 1
        m = q
    else:
        m <<= 23 - e
    if e > 127:
        return sign | 0x7F800000
    return sign | ((e + 127) << 23) | (m & 0x7FFFFF)


def _float32_bits(v):
    """A Python number's float32 bit pattern, rounded once (to nearest even; past float32's range to inf, below its
    smallest subnormal to 0; NaN kept). bool is 1.0 / 0.0."""
    if isinstance(v, bool):
        v = int(v)
    if isinstance(v, int):
        return _float32_bits_of_int(v)
    if math.isnan(v):
        return 0x7FC00000 | (0x80000000 if math.copysign(1.0, v) < 0 else 0)
    with np.errstate(over="ignore", under="ignore"):
        return int(np.array([v], dtype=np.float64).astype(np.float32).view(np.uint32)[0])


def _bfloat16_bits(f32_bits):
    """float32 bits -> bfloat16 bits, rounded to nearest even (torch's float -> bfloat16; NaN stays NaN)."""
    if (f32_bits & 0x7FFFFFFF) > 0x7F800000:
        return ((f32_bits >> 16) | 0x0040) & 0xFFFF
    return ((f32_bits + 0x7FFF + ((f32_bits >> 16) & 1)) >> 16) & 0xFFFF


def number_operand(b, dtype):
    """(bits, number_class) of the Python number b in the comparison dtype ("bfloat16" / "float32" / "int32"):
    float32 rounded once; bfloat16 through float32 (two roundings), sent as bf16_bits << 16; int32 exactly (bool as
    0 / 1), with an int past int32's range classified above / below every element."""
    if dtype == "int32":
        v = int(b)
        if v > _INT32_MAX:
            return 0, NUMBER_ABOVE_ALL
        if v < _INT32_MIN:
            return 0, NUMBER_BELOW_ALL
        return v & 0xFFFFFFFF, NUMBER_IN_RANGE
    bits = _float32_bits(b)
    if dtype == "bfloat16":
        bits = _bfloat16_bits(bits) << 16
    return bits, NUMBER_IN_RANGE


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_compare(a, b, *, op, memory_config=None):
    """torch.<op>(a, b) as torch.bool held in BFLOAT16 (1.0 / 0.0), the broadcast shape, TILE.

    One device program per call: validate, allocate the output, build one descriptor, dispatch once.
    """
    axes = validate(a, b, op=op, memory_config=memory_config)

    out_shape = broadcast_shape(tuple(a.shape), None if is_number(b) else tuple(b.shape))
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(out_shape)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        a.device(),
        memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )
    if is_number(b):
        number = number_operand(b, axes["dtype"])
        descriptor = create_program_descriptor(a, None, output, op=op, dtype=axes["dtype"], number=number)
        # No b tensor: the output tensor is last in the list.
        return ttnn.generic_op([a, output], descriptor)
    descriptor = create_program_descriptor(a, b, output, op=op, dtype=axes["dtype"])
    # The output tensor is last in the list.
    return ttnn.generic_op([a, b, output], descriptor)
