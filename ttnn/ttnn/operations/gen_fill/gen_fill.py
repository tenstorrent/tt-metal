# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_fill: out[i] = cast_T(fill_value) for every position of the output tensor.

One device program per call (a single writer kernel). No value of input_tensor is read; it
supplies shape, dtype, layout and (by default) placement only. The call forms are ttnn.fill's:

- gen_fill(x, v, output_tensor=out): the result is written into out's own buffer (which may be
  x itself) and out is returned. This is the production form of the model, and it keeps the
  production value contract (rule 7): a bool, a float for an integer tensor, or a value outside
  T's range is refused with ValueError before anything is dispatched.
- gen_fill(x, v[, memory_config=mc]): a new tensor of x's shape, dtype and layout is allocated
  in mc (default: x's memory config) and returned, holding the value ttnn.fill gives: a float
  for an integer tensor truncates toward zero, an integer wraps into uint32 (uint16 refuses a
  value outside [0, 65535], as ttnn.fill does), a float32 denormal is flushed to zero (signed for
  float32, +0.0 for bfloat16), and bfloat16 keeps the upper 16 bits of the float32 value (as
  ttnn.fill does, -0.0 gives +0.0 and NaN gives 0x7f80). See fill_bits().
"""

from __future__ import annotations

import math
import struct

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import gen_fill_program_descriptor as _pd

FLT_MAX = 3.4028234663852886e38
_FLT_MAX_INT = int(FLT_MAX)
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
_FLOAT32_MANTISSA_BITS = 24


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS. `inputs` is (scenario,), a dict with "shape", "dtype", "layout",
# "fill_value" and optionally "placement" (the output's; DRAM interleaved when absent, as in
# every production call). Placement is deliberately NOT a tagger axis: feature_spec.TARGET has no
# placement axis, and a tagger would add "-placement=..." to every golden test id (the golden
# conftest names tests by id). It is gated in validate() against SUPPORTED_PLACEMENTS instead.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_alignment(inputs, axes):
    # The tile plane is (shape[-2], shape[-1]); [N] is the plane [1, N].
    shape = tuple(inputs[0]["shape"])
    h = 1 if len(shape) < 2 else shape[-2]
    w = shape[-1]
    if w % 32:
        return "w_non_aligned"
    return "h_non_aligned" if h % 32 else "tile_aligned"


def scenario_placement(inputs):
    return inputs[0].get("placement", "dram_interleaved")


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.int32, ttnn.bfloat16, ttnn.uint32, ttnn.uint16],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["w_non_aligned", "h_non_aligned", "tile_aligned"],
}

# Output placement (buffer type + memory layout). Not a golden axis (see INPUT_TAGGERS); checked by
# validate() with the same UnsupportedAxisValue refusal as a SUPPORTED axis.
# L1 shards (height, width, block, ND) are filled in
# place by the cores that hold them (regime R4). DRAM shards stay refused.
SUPPORTED_PLACEMENTS = [
    "dram_interleaved",
    "l1_interleaved",
    "l1_height_sharded",
    "l1_width_sharded",
    "l1_block_sharded",
    "l1_nd_sharded",
]


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Contract checks (ValueError). They run before the support gate so a contract violation is
# never reported as a support refusal.
# ---------------------------------------------------------------------------

_FLOAT_DTYPES = (ttnn.float32, ttnn.bfloat16)
# Integer dtypes: (bits, lowest int accepted, highest int accepted). An unsigned dtype takes a
# negative int as ttnn.fill does (two's-complement wrap); the production form takes only T's range.
_INT_DTYPES = {
    ttnn.int32: (32, INT32_MIN, INT32_MAX),
    ttnn.uint32: (32, INT32_MIN, 2**32 - 1),
    ttnn.uint16: (16, 0, 2**16 - 1),  # ttnn.fill refuses a negative value for uint16 (RuntimeError)
}
_STRICT_INT_RANGE = {ttnn.int32: (INT32_MIN, INT32_MAX), ttnn.uint32: (0, 2**32 - 1), ttnn.uint16: (0, 2**16 - 1)}


def _on_device(tensor) -> bool:
    return ttnn.is_tensor_storage_on_device(tensor)


def _placement(memory_config) -> str:
    buffer = {ttnn.BufferType.DRAM: "dram", ttnn.BufferType.L1: "l1"}.get(memory_config.buffer_type, "other")
    layout = str(memory_config.memory_layout).rsplit(".", 1)[-1].rsplit(":", 1)[-1].lower()
    return f"{buffer}_{layout}"


# Integer dtypes ttnn.fill itself refuses, with this message (a RuntimeError; UnsupportedAxisValue is
# one, via NotImplementedError), so a caller matching ttnn.fill's error text matches gen_fill's.
_REFUSED_INT_DTYPES = (ttnn.int8, ttnn.uint8)


class FillValueOutOfRange(ValueError, RuntimeError):
    """A fill value outside T's range: a ValueError (gen_fill's contract) and a RuntimeError (what
    ttnn.fill raises for a uint16 fill value outside [0, 65535])."""


def _check_integer_dtype(dtype):
    if dtype in _REFUSED_INT_DTYPES:
        raise UnsupportedAxisValue(
            f"gen_fill: Unary: UnaryOpType::FILL does not support integer input dtype {dtype} "
            f"(dtype not in SUPPORTED {SUPPORTED['dtype']})"
        )


def _check_input_tensor(input_tensor):
    if not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError(f"gen_fill: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not _on_device(input_tensor):
        raise ValueError("gen_fill: input_tensor must be on the device")
    shape = tuple(input_tensor.shape)
    if len(shape) < 1:
        raise ValueError(f"gen_fill: input_tensor must have rank >= 1, got shape {shape}")
    if math.prod(shape) < 1:
        raise ValueError(f"gen_fill: input_tensor must hold at least one element, got shape {shape}")


def _check_fill_value(dtype, fill_value, strict):
    if not isinstance(fill_value, (int, float)) or (strict and isinstance(fill_value, bool)):
        raise ValueError(f"gen_fill: fill_value must be a Python int or float, got {type(fill_value).__name__}")
    fill_value = int(fill_value) if isinstance(fill_value, bool) else fill_value
    if dtype in _INT_DTYPES:
        if isinstance(fill_value, float):
            if strict:
                raise ValueError(f"gen_fill: a float fill_value cannot fill a {dtype} tensor")
            if dtype == ttnn.uint16:
                # ttnn.fill: as_int = (int)(float)v (NaN / out of int32 -> INT32_MIN), refused unless
                # 0 <= as_int <= 65535.
                as_int = _float_to_int32(_float32_of(fill_value))
                if not 0 <= as_int <= 2**16 - 1:
                    raise FillValueOutOfRange(f"gen_fill: FILL value {as_int} out of range for UInt16")
            return
        low, high = _STRICT_INT_RANGE[dtype] if strict else _INT_DTYPES[dtype][1:]
        if not low <= fill_value <= high:
            raise FillValueOutOfRange(f"gen_fill: fill_value {fill_value} is outside the {dtype} range")
        return
    if isinstance(fill_value, int):
        if abs(fill_value) > _FLT_MAX_INT:
            raise ValueError(f"gen_fill: fill_value {fill_value} exceeds the float32 range")
    elif strict and math.isfinite(fill_value) and abs(fill_value) > FLT_MAX:
        raise ValueError(f"gen_fill: fill_value {fill_value!r} exceeds the float32 range")


def _check_output_tensor(input_tensor, output_tensor):
    if not isinstance(output_tensor, ttnn.Tensor):
        raise ValueError(f"gen_fill: output_tensor must be a ttnn.Tensor, got {type(output_tensor).__name__}")
    if not _on_device(output_tensor):
        raise ValueError("gen_fill: output_tensor must be on the device")
    if output_tensor.device().id() != input_tensor.device().id():
        raise ValueError("gen_fill: output_tensor must be on the device of input_tensor")
    if tuple(output_tensor.shape) != tuple(input_tensor.shape):
        raise ValueError(
            f"gen_fill: output shape {tuple(output_tensor.shape)} != input shape {tuple(input_tensor.shape)}"
        )
    if output_tensor.dtype != input_tensor.dtype:
        raise ValueError(f"gen_fill: output dtype {output_tensor.dtype} != input dtype {input_tensor.dtype}")
    if output_tensor.layout != input_tensor.layout:
        raise ValueError(f"gen_fill: output layout {output_tensor.layout} != input layout {input_tensor.layout}")


def _output_memory_config(input_tensor, output_tensor, memory_config):
    if output_tensor is not None:
        return output_tensor.memory_config()
    return input_tensor.memory_config() if memory_config is None else memory_config


def _scenario(input_tensor, fill_value, out_memory_config):
    return (
        {
            "shape": tuple(int(d) for d in input_tensor.shape),
            "dtype": input_tensor.dtype,
            "layout": input_tensor.layout,
            "fill_value": fill_value,
            "placement": _placement(out_memory_config),
        },
    )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, fill_value, output_tensor=None, memory_config=None):
    _check_input_tensor(input_tensor)
    if output_tensor is not None:
        _check_output_tensor(input_tensor, output_tensor)
    if memory_config is not None and not isinstance(memory_config, ttnn.MemoryConfig):
        raise ValueError(f"gen_fill: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")

    _check_integer_dtype(input_tensor.dtype)
    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    inputs = _scenario(input_tensor, fill_value, _output_memory_config(input_tensor, output_tensor, memory_config))
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_fill: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    placement = scenario_placement(inputs)
    if placement not in SUPPORTED_PLACEMENTS:
        raise UnsupportedAxisValue(f"gen_fill: placement={placement!r} not in SUPPORTED {SUPPORTED_PLACEMENTS}")

    for excluded in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in excluded.items()):
            raise ExcludedCell(f"gen_fill: unsupported combination (refinement candidate): {excluded}")

    _check_fill_value(input_tensor.dtype, fill_value, strict=output_tensor is not None)


# ---------------------------------------------------------------------------
# Element conversion: e = cast_T(fill_value) as a 32-bit word (a 16-bit element in both halves)
# ---------------------------------------------------------------------------


def _float_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:  # rounds past FLT_MAX: +-inf, as a C float conversion gives
        return 0xFF800000 if value < 0 else 0x7F800000


def _int_to_float32_exact(value: int) -> float:
    """Round an int to float32 once, ties to even, as a float that packs without a second rounding.

    float(value) rounds to 53 bits first, which double-rounds ints wider than 2**53.
    """
    magnitude = abs(value)
    if magnitude <= 2**53:
        return float(value)
    shift = magnitude.bit_length() - _FLOAT32_MANTISSA_BITS
    q, r = divmod(magnitude, 1 << shift)
    half = 1 << (shift - 1)
    if r > half or (r == half and q & 1):
        q += 1
    if q == 1 << _FLOAT32_MANTISSA_BITS:
        q >>= 1
        shift += 1
    rounded = float(q << shift)
    return -rounded if value < 0 else rounded


def _float32_bits_of(fill_value) -> int:
    if isinstance(fill_value, int):
        return _float_bits(_int_to_float32_exact(fill_value))
    return _float_bits(fill_value)


def _float32_of(fill_value) -> float:
    return struct.unpack("<f", struct.pack("<I", _float32_bits_of(fill_value)))[0]


def _float_to_int32(f32: float) -> int:
    """C (int32_t)f: truncation toward zero; NaN or out of range gives INT32_MIN (x86 indefinite)."""
    if not math.isfinite(f32) or not INT32_MIN <= math.trunc(f32) <= INT32_MAX:
        return INT32_MIN
    return math.trunc(f32)


def _float_to_int_bits(dtype, fill_value: float) -> int:
    """ttnn.fill's float -> integer conversion, measured black-box (Refinement 6): the value is
    rounded to float32 and truncated toward zero.
    - int32 (and uint16, whose range validate() already enforced): (int32_t)f, NaN / out of range
      gives 0x80000000.
    - uint32: (int64_t)f kept to its low 32 bits (wraps modulo 2**32: -1.0 -> 0xffffffff,
      1e10 -> 0x540be400, 4294967295.0 -> 0); NaN, +-inf and |f| >= 2**63 give 0."""
    bits = _INT_DTYPES[dtype][0]
    f32 = _float32_of(fill_value)
    if dtype == ttnn.uint32:
        if not math.isfinite(f32) or abs(math.trunc(f32)) >= 2**63:
            return 0
        return math.trunc(f32) & 0xFFFFFFFF
    return _float_to_int32(f32) & ((1 << bits) - 1)


def _flush_denormal(word32: int) -> int:
    """ttnn.fill flushes a float32 denormal (exponent field 0) to a zero of the same sign."""
    return word32 & 0x80000000 if word32 & 0x7F800000 == 0 else word32


def fill_bits(dtype, fill_value) -> int:
    """The 32-bit word of e; fill_value must already have passed validate().

    Float rule of ttnn.fill (measured black-box, Refinement 6): the value is rounded to float32
    first; if that float32 is a denormal (|f| < 1.17549435e-38, exponent field 0) it is flushed to
    zero. float32 keeps the sign (-1e-40 -> -0.0); bfloat16 never keeps the sign of a zero
    (-1e-40 and -0.0 -> +0.0). A double that rounds up to the min normal 0x00800000 is not flushed.
    """
    fill_value = int(fill_value) if isinstance(fill_value, bool) else fill_value
    if dtype == ttnn.float32:
        return _flush_denormal(_float32_bits_of(fill_value))
    if dtype == ttnn.bfloat16:
        if isinstance(fill_value, float) and math.isnan(fill_value):
            half = 0x7F80  # what ttnn.fill writes for NaN
        else:
            word = _flush_denormal(_float32_bits_of(fill_value))
            half = 0 if word & 0x7FFFFFFF == 0 else word >> 16  # no -0.0 in ttnn.fill's bfloat16
        return half | (half << 16)
    bits = _INT_DTYPES[dtype][0]
    if isinstance(fill_value, float):
        word = _float_to_int_bits(dtype, fill_value)
    else:
        word = fill_value & ((1 << bits) - 1)
    return word | (word << 16) if bits == 16 else word


def _sign_bits(element_bytes: int, word: int) -> int:
    return word & (0x80008000 if element_bytes == 2 else 0x80000000)


# ---------------------------------------------------------------------------
# Plan report and descriptor cache
# ---------------------------------------------------------------------------


def _plan(tensor):
    return _pd.make_plan(tensor, _pd.current_knobs())


def gen_fill_plan(input_tensor) -> dict:
    """The plan a call on input_tensor dispatches, with the role of every core. No dispatch."""
    plan = _plan(input_tensor)
    assignment = _pd.core_assignment(plan)
    units_per_core = {(core.x, core.y): n for core, _, n in assignment}
    report = {
        "regime": plan.regime,
        "num_cores": plan.num_cores,
        "core_ranges": [((r.start.x, r.start.y), (r.end.x, r.end.y)) for r in plan.all_cores.ranges()],
        "fill_row_source": plan.fill_row_source,
        "fill_row_depth": plan.fill_row_depth,
        "segment_bytes": plan.geometry.segment_bytes,
        "roles": {(core.x, core.y): "fill_writer" for core, _, _ in assignment},
    }
    if plan.regime == _pd.REGIME_SHARD_LOCAL:
        report.update(shard_bank_bytes=plan.geometry.segment_bytes)
    elif plan.regime != _pd.REGIME_RM_CHUNKS:
        report.update(
            tiles_per_core=units_per_core,
            block_w_tiles=plan.block_units,
            segments_per_tile=plan.geometry.segments_per_unit,
        )
    else:
        report.update(
            chunks_per_core=units_per_core,
            rm_chunk_bytes=plan.geometry.unit_byte_stride,
            num_rm_chunks=plan.geometry.num_units,
        )
    return report


_DESCRIPTOR_CACHE = {}


def _cache_key(tensor, sign_bits):
    return (
        sign_bits,
        tensor.device().id(),
        tuple(tensor.shape),
        tensor.dtype,
        tensor.layout,
        # The tile sizes every page (two tensors differing only in tile need distinct programs).
        tuple(tensor.tile.tile_shape),
        tuple(tensor.tile.face_shape),
        str(tensor.memory_config()),
        _pd.current_knobs(),
    )


def _cached_descriptor(output_tensor, sign_bits):
    key = _cache_key(output_tensor, sign_bits)
    entry = _DESCRIPTOR_CACHE.get(key)
    if entry is None:
        plan = _plan(output_tensor)
        entry = (*_pd.create_program_descriptor(output_tensor, plan, sign_bits), plan)
        _DESCRIPTOR_CACHE[key] = entry
    return entry


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gen_fill(input_tensor, fill_value, *, memory_config=None, output_tensor=None):
    """The call forms of ttnn.fill: (input_tensor, fill_value, *, memory_config=None, output_tensor=None); one program."""
    validate(input_tensor, fill_value, output_tensor, memory_config)
    if output_tensor is None:
        output_tensor = ttnn.allocate_tensor_on_device(
            input_tensor.shape,
            input_tensor.dtype,
            input_tensor.layout,
            input_tensor.device(),
            _output_memory_config(input_tensor, None, memory_config),
        )
        # ttnn.fill's output carries the input's tensor topology, not the allocator's default.
        output_tensor.update_tensor_topology(input_tensor.tensor_topology())
    word = fill_bits(output_tensor.dtype, fill_value)
    descriptor, writer, plan = _cached_descriptor(output_tensor, _sign_bits(output_tensor.element_size(), word))
    _pd.set_call_args(descriptor, writer, plan, output_tensor, word)
    ttnn.generic_op([output_tensor], descriptor)
    return output_tensor
