# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_where — torch.where(cond, a, b) / x.masked_fill(mask, v) (= where(mask, v, x)) as ONE device program.

out[i] = a[map_a(i)] if (bits(cond[map_c(i)]) & cmask) != 0 else b[map_b(i)], over the torch broadcast shape, giving
torch's bits for every element. See op_design.md for the blocking model and the compute-path (data-format) regimes.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(). INVALID lives in
eval/golden_tests/aten_where/feature_spec.py (empty for this op), never here.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_where_program_descriptor import create_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the prompt: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------

TILE = 32


def broadcast_shape(*shapes):
    """torch's broadcast shape of the tensor operands' shapes (None, a Python number, is skipped). ValueError if
    they do not broadcast."""
    shapes = [tuple(s) for s in shapes if s is not None]
    rank = max(len(s) for s in shapes)
    out = []
    for i in range(rank):
        sizes = {s[i - rank + len(s)] for s in shapes if i - rank + len(s) >= 0} - {1}
        if len(sizes) > 1:
            raise ValueError(f"aten_where: shapes {shapes} do not broadcast")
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


def tag_cond_bcast(inputs, axes):
    return _kind(inputs[0], broadcast_shape(*inputs))


def tag_a_bcast(inputs, axes):
    return _kind(inputs[1], broadcast_shape(*inputs))


def tag_b_bcast(inputs, axes):
    return _kind(inputs[2], broadcast_shape(*inputs))


def tag_output(inputs, axes):
    """operand_shape when an operand has the output's shape; outer when the output is larger than every operand."""
    kinds = (axes["cond_bcast"], axes["a_bcast"], axes["b_bcast"])
    return "operand_shape" if "none" in kinds else "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when the output's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    h, w = _last2(broadcast_shape(*inputs))
    return "tile_aligned" if h % TILE == 0 and w % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {
    "cond_bcast": tag_cond_bcast,
    "a_bcast": tag_a_bcast,
    "b_bcast": tag_b_bcast,
    "output": tag_output,
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0: a bool mask (bfloat16 holder) selecting between two float32 values, TILE, tile-aligned.
#    Refinement 1: every broadcast kind of every operand, and a Python number in either or both value positions.
#    Refinement 2: every result dtype and cond holder (the four data-format compute paths V32/V16 x C16/C32).
#    Refinement 4: non-tile-aligned outputs (the writer's edge-tile zeroing epilogue: zeros in the tile padding).
#    One entry per TARGET axis (feature_spec.py), so every out-of-rectangle cell refuses.
# ---------------------------------------------------------------------------

_BCAST_KINDS = ["none", "batch", "row", "col", "scalar"]

SUPPORTED = {
    "dtype": ["float32", "bfloat16", "int32", "bool"],
    "cond_dtype": ["bfloat16", "float32", "int32"],
    "layout": [ttnn.TILE_LAYOUT],
    "cond_bcast": list(_BCAST_KINDS),
    "a_bcast": _BCAST_KINDS + ["number"],
    "b_bcast": _BCAST_KINDS + ["number"],
    "output": ["operand_shape"],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none inside the Phase 0 rectangle.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Contract tables (ValueError side of validate())
# ---------------------------------------------------------------------------

DTYPE_NAMES = ("float32", "bfloat16", "int32", "bool")
# The ttnn dtype holding each result dtype: bool is held in bfloat16 as 1.0 / 0.0.
HOLDER = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32, "bool": ttnn.bfloat16}
# A tensor operand's holder -> its result dtype name (when `dtype` is None).
_HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}
COND_HOLDER_NAME = {ttnn.bfloat16: "bfloat16", ttnn.float32: "float32", ttnn.int32: "int32"}
_F32_MAX = 3.4028234663852886e38
_I32_MIN, _I32_MAX = -(2**31), 2**31 - 1


def _is_number(v):
    """A Python number operand. Exact types: numpy scalars (np.float64 subclasses float) and torch tensors are not."""
    return type(v) in (bool, int, float)


def _shape(t):
    return tuple(int(d) for d in t.shape)


def _is_sharded(memory_config):
    return memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def number_bits(v, result):
    """The 32-bit pattern of Python number `v` converted to the result dtype as torch converts a scalar (torch.where's
    rule for float32 / bfloat16, masked_fill's for int32 / bool). 16-bit patterns are in the low half. Host-side
    parameter derivation (CPU torch), never a device dispatch. Raises ValueError for a number the result cannot hold."""
    import torch  # local: ttnn forbids a global torch import

    true = torch.ones(1, dtype=torch.bool)
    try:
        if result == "float32":
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if math.isfinite(fv) and abs(fv) > _F32_MAX:
                    raise ValueError(f"aten_where: {v!r} does not fit float32")
            t = torch.where(true, v, torch.zeros(1, dtype=torch.float32))
            return int(t.view(torch.int32)[0].item()) & 0xFFFFFFFF
        if result == "bfloat16":
            t = torch.where(true, v, torch.zeros(1, dtype=torch.bfloat16))
            return int(t.view(torch.int16)[0].item()) & 0xFFFF
        if result == "int32":
            if isinstance(v, float):
                if not math.isfinite(v) or not (_I32_MIN <= math.trunc(v) <= _I32_MAX):
                    raise ValueError(f"aten_where: {v!r} does not fit int32")
            elif not (_I32_MIN <= int(v) <= _I32_MAX):
                raise ValueError(f"aten_where: {v!r} does not fit int32")
            t = torch.zeros(1, dtype=torch.int32).masked_fill(true, v)
            return int(t[0].item()) & 0xFFFFFFFF
        # bool: v != 0 (NaN true), written as bfloat16 1.0 / 0.0
        t = torch.zeros(1, dtype=torch.bool).masked_fill(true, v)
        return 0x3F80 if bool(t[0].item()) else 0x0000
    except (RuntimeError, OverflowError) as exc:
        raise ValueError(f"aten_where: number {v!r} cannot be converted to {result}: {exc}") from exc


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _contract(cond, a, b, dtype, memory_config):
    """The ValueError checks (op_design.md "Entry-point contract"), in order. Returns (result dtype name, shapes, the
    32-bit patterns of the number operands: None for a tensor)."""
    if dtype is not None and (not isinstance(dtype, str) or dtype not in DTYPE_NAMES):
        raise ValueError(f"aten_where: dtype {dtype!r} is not one of {DTYPE_NAMES} or None")
    if not isinstance(cond, ttnn.Tensor):
        raise ValueError(f"aten_where: cond must be a ttnn.Tensor, got {type(cond).__name__}")
    if cond.dtype not in COND_HOLDER_NAME:
        raise ValueError(f"aten_where: cond dtype {cond.dtype} is not bfloat16, float32 or int32")
    for name, v in (("a", a), ("b", b)):
        if not (isinstance(v, ttnn.Tensor) or _is_number(v)):
            raise ValueError(f"aten_where: {name} must be a ttnn.Tensor or a Python bool/int/float, got {type(v)}")
    tensors = [v for v in (a, b) if isinstance(v, ttnn.Tensor)]
    if not tensors and dtype is None:
        raise ValueError("aten_where: a and b are both numbers; dtype is required")
    if dtype is None:
        if tensors[0].dtype not in _HOLDER_NAME:
            raise ValueError(f"aten_where: tensor operand dtype {tensors[0].dtype} holds no result dtype")
        result = _HOLDER_NAME[tensors[0].dtype]
    else:
        result = dtype
    if len(tensors) == 2 and tensors[0].dtype != tensors[1].dtype:
        raise ValueError(f"aten_where: a and b have different dtypes ({tensors[0].dtype}, {tensors[1].dtype})")
    for t in tensors:
        if t.dtype != HOLDER[result]:
            raise ValueError(f"aten_where: a {t.dtype} tensor operand cannot hold a {result} result")
    all_tensors = [cond] + tensors
    for t in all_tensors:
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError("aten_where: every tensor operand must be on device")
    dev0 = cond.device()
    for t in tensors:
        d = t.device()
        if d is not dev0 and d.id() != dev0.id():
            raise ValueError("aten_where: tensor operands are on different devices")
    shapes = (_shape(cond), None if _is_number(a) else _shape(a), None if _is_number(b) else _shape(b))
    broadcast_shape(*shapes)  # ValueError if they do not broadcast
    # ValueError if the result cannot hold a number; the bits are the number's RT arg (computed once per call).
    bits = tuple(number_bits(v, result) if _is_number(v) else None for v in (a, b))
    for t in all_tensors:
        if _is_sharded(t.memory_config()):
            raise ValueError("aten_where: sharded operands are not accepted (interleaved only)")
    if memory_config is not None and _is_sharded(memory_config):
        raise ValueError("aten_where: the output memory_config must be interleaved")
    return result, shapes, bits


def _tag(cond, a, b, result, shapes):
    tensors = [t for t in (cond, a, b) if isinstance(t, ttnn.Tensor)]
    layout = next((t.layout for t in tensors if t.layout != ttnn.TILE_LAYOUT), ttnn.TILE_LAYOUT)
    axes = {"dtype": result, "cond_dtype": COND_HOLDER_NAME[cond.dtype], "layout": layout}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(shapes, axes)
    return axes


def _gate(cond, a, b, dtype, memory_config):
    """validate()'s body: contract checks (ValueError) first, then the support gate (UnsupportedAxisValue /
    ExcludedCell). Returns (tagged axes, number bits of a and b): the entry point reuses the bits the contract already
    derived instead of converting each number twice."""
    result, shapes, bits = _contract(cond, a, b, dtype, memory_config)
    axes = _tag(cond, a, b, result, shapes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_where: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_where: unsupported combination (refinement candidate): {exc}")
    return axes, bits


def validate(cond, a, b, *, dtype=None, memory_config=None):
    """Contract checks (ValueError) first, then the support gate (UnsupportedAxisValue / ExcludedCell). Returns the
    tagged axes."""
    return _gate(cond, a, b, dtype, memory_config)[0]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_where(cond, a, b, *, dtype: str = None, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor:
    """torch.where(cond != 0, a, b) over the broadcast shape, bit-exact; one device program per call."""
    axes, (number_a, number_b) = _gate(cond, a, b, dtype, memory_config)  # validate() first
    result = axes["dtype"]

    device = cond.device()
    out_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    out_shape = broadcast_shape(
        _shape(cond), None if _is_number(a) else _shape(a), None if _is_number(b) else _shape(b)
    )

    # Always a new buffer (never an operand). allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(out_shape)),
        HOLDER[result],
        ttnn.TILE_LAYOUT,
        device,
        out_memory_config,
    )

    program_descriptor = create_program_descriptor(cond, a, b, output, axes, number_a, number_b)

    io_tensors = [t for t in (cond, a, b) if isinstance(t, ttnn.Tensor)] + [output]  # output last
    return ttnn.generic_op(io_tensors, program_descriptor)
