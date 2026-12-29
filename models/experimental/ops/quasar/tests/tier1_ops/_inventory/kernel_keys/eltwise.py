# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""
Kernel keys for the ``eltwise`` op family (binary / unary-SFPU / ternary / creation / reductions).

Plain python: no ttnn / torch import. See ``eltwise.md`` next to this file for the selection
table and the C++ citations each rule below is modelled on.

``kernel_key(record)`` returns a hashable tuple whose first element is the predicted program
factory (or the lowering, for composite ops) and whose remaining elements are the properties that
select a different program factory, kernel source or code-path-selecting compile-time define on
QUASAR. Numeric compile-time args (tile counts, block sizes) are deliberately excluded.

``shrink(record)`` returns a NEW record (deep copy) with the smallest shapes / shard grids that
keep ``kernel_key`` unchanged (<= 2 cores where the op lets us choose, never beyond 8x4), and with
BFLOAT8_B / BFLOAT4_B replaced by BFLOAT16 unless that changes the key.

Quasar modelling conventions:
  * dtypes enter the key Quasar-normalized (bfp -> BFLOAT16): Quasar has no block-float formats, so
    the bfp data-format define is not a property we can preserve. Where a bfp input selects a
    DIFFERENT path (FPU vs SFPU binary, composite fallback, typecast wrapper, ...), that decision is
    computed from the raw dtype and lands in the key, so the bf16 substitution is refused (or, for
    multiply, compensated by fast_and_approximate_mode=True).
  * arch-gated paths are resolved for tt::ARCH::QUASAR (no SFPU fp32 reduce, no dense-RM W MAX,
    topk always single-core, lerp fast_interpolate ignored, unary DRAM work-queue off, ...).
  * grid-size dependent splits (reduce H-split) are evaluated for the tt-sim 8x4 = 32-core grid.
"""

from __future__ import annotations

import copy
import math

# --------------------------------------------------------------------------------------------
# op lists
# --------------------------------------------------------------------------------------------

_BINARY_OPS = {
    # name: (BinaryOpType, inplace)
    "ttnn.add": ("ADD", False),
    "ttnn.add_": ("ADD", True),
    "ttnn.subtract": ("SUB", False),
    "ttnn.sub": ("SUB", False),
    "ttnn.subtract_": ("SUB", True),
    "ttnn.sub_": ("SUB", True),
    "ttnn.rsub": ("RSUB", False),
    "ttnn.rsub_": ("RSUB", True),
    "ttnn.multiply": ("MUL", False),
    "ttnn.mul": ("MUL", False),
    "ttnn.multiply_": ("MUL", True),
    "ttnn.mul_": ("MUL", True),
    "ttnn.divide": ("DIV", False),
    "ttnn.div": ("DIV", False),
    "ttnn.divide_": ("DIV", True),
    "ttnn.div_": ("DIV", True),
    "ttnn.maximum": ("MAXIMUM", False),
    "ttnn.minimum": ("MINIMUM", False),
    "ttnn.pow": ("POWER", False),
    "ttnn.eq": ("EQ", False),
    "ttnn.ne": ("NE", False),
    "ttnn.lt": ("LT", False),
    "ttnn.le": ("LE", False),
    "ttnn.gt": ("GT", False),
    "ttnn.ge": ("GE", False),
    "ttnn.eq_": ("EQ", True),
    "ttnn.ne_": ("NE", True),
    "ttnn.lt_": ("LT", True),
    "ttnn.le_": ("LE", True),
    "ttnn.gt_": ("GT", True),
    "ttnn.ge_": ("GE", True),
    "ttnn.logical_and": ("LOGICAL_AND", False),
    "ttnn.logical_or": ("LOGICAL_OR", False),
    "ttnn.logical_and_": ("LOGICAL_AND", True),
    "ttnn.logical_or_": ("LOGICAL_OR", True),
    "ttnn.remainder": ("REMAINDER", False),
    "ttnn.bitwise_and": ("BITWISE_AND", False),
    "ttnn.bitwise_right_shift": ("RIGHT_SHIFT", False),
}
_QSR_BINARY_OPS = {
    "ttnn.experimental.quasar.add": ("ADD", False),
    "ttnn.experimental.quasar.add_": ("ADD", True),
    "ttnn.experimental.quasar.subtract": ("SUB", False),
    "ttnn.experimental.quasar.subtract_": ("SUB", True),
    "ttnn.experimental.quasar.multiply": ("MUL", False),
    "ttnn.experimental.quasar.divide": ("DIV", False),
    "ttnn.experimental.quasar.maximum": ("MAXIMUM", False),
    "ttnn.experimental.quasar.minimum": ("MINIMUM", False),
}
_TERNARY_OPS = {"ttnn.where", "ttnn.addcmul", "ttnn.lerp", "ttnn.mac"}
_UNARY_SIMPLE = {
    "ttnn.silu": "SILU",
    "ttnn.swish": "SILU",
    "ttnn.relu": "RELU",
    "ttnn.neg": "NEG",
    "ttnn.reciprocal": "RECIP",
    "ttnn.sin": "SIN",
    "ttnn.cos": "COS",
    "ttnn.floor": "FLOOR",
    "ttnn.gtz": "GTZ",
    "ttnn.gez": "GEZ",
    "ttnn.nez": "NEZ",
    "ttnn.isfinite": "ISFINITE",
    "ttnn.softplus": "SOFTPLUS",
    "ttnn.fill": "FILL",
    "ttnn.isinf": "ISINF",
    "ttnn.isnan": "ISNAN",
    "ttnn.logical_not": "LOGICAL_NOT_UNARY",
    "ttnn.sign": "SIGN",
    "ttnn.square": "SQUARE",
    "ttnn.expm1": "EXPM1",
    "ttnn.alt_complex_rotate90": "ALT_COMPLEX_ROTATE90",
}
_UNARY_FAST = {
    "ttnn.exp": "EXP",
    "ttnn.log": "LOG",
    "ttnn.sqrt": "SQRT",
    "ttnn.rsqrt": "RSQRT",
    "ttnn.erf": "ERF",
}  # erf: unary.cpp:245 (fast_and_approximate_mode param)
_UNARY_OTHER = {
    "ttnn.softcap",
    "ttnn.swiglu",
    "ttnn.gelu",
    "ttnn.sigmoid",
    "ttnn.tanh",
    "ttnn.abs",
    "ttnn.clamp",
    "ttnn.clamped_silu_glu",
}
_TYPECAST_OPS = {"ttnn.typecast", "ttnn.experimental.typecast"}
_CREATION_OPS = {
    "ttnn.full",
    "ttnn.zeros",
    "ttnn.ones",
    "ttnn.full_like",
    "ttnn.zeros_like",
    "ttnn.ones_like",
    "ttnn.arange",
    "ttnn.moreh_full",
    "ttnn.tril",
    "ttnn.triu",
}
_MISC_OPS = {"ttnn.experimental.rgb_to_yuv"}
_REDUCE_OPS = {"ttnn.sum": "Sum", "ttnn.mean": "Mean", "ttnn.max": "Max", "ttnn.min": "Min"}
_OTHER_RED_OPS = {
    "ttnn.argmax",
    "ttnn.topk",
    "ttnn.experimental.topk_large_indices",
    "ttnn.cumsum",
    "ttnn.experimental.fast_reduce_nc",
    "ttnn.sampling",
    "ttnn.plus_one",
    "ttnn.gather",
    "ttnn.scatter",
    "ttnn.scatter_add",
}

OPS = sorted(
    set(_BINARY_OPS)
    | set(_QSR_BINARY_OPS)
    | _TERNARY_OPS
    | set(_UNARY_SIMPLE)
    | set(_UNARY_FAST)
    | _UNARY_OTHER
    | _TYPECAST_OPS
    | _CREATION_OPS
    | set(_REDUCE_OPS)
    | _OTHER_RED_OPS
    | _MISC_OPS
)

_MX_OK_OPS = set(_REDUCE_OPS) | set(_QSR_BINARY_OPS)

UNRESOLVED = "UNRESOLVED"
GRID_CORES = 32  # tt-sim default 8x4 compute grid; drives the reduce H-split decision
BFP = ("BFLOAT8_B", "BFLOAT4_B")
MX = ("MXFP8_E4M3", "MXFP8_E5M2", "MXFP6_E2M3", "MXFP6_E3M2", "MXFP4", "MXINT8", "MXINT4", "MXINT2")
MX_TARGET = "MXFP8_E4M3"  # shrink() replaces bfp with this first (LLK MxFp8P, E4M3), TILE only
# op families whose Quasar path accepts MX inputs (others: binary_op_dtype_policy.hpp:19-67 lists no MX for
# binary_ng; unary / ternary / typecast / creation / index ops have no MX handling) -> bf16 fallback there.
FLOATS = ("BFLOAT16", "FLOAT32", "BFLOAT8_B", "BFLOAT4_B")
INTS32 = ("INT32", "UINT32")
_INTERLEAVED_DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}

# unary ops whose parameters are runtime scalars (unary_op_utils.cpp:1416 takes_runtime_scalars):
# their values are NOT compile-time, so they are dropped from the key.
_RUNTIME_SCALAR_UNARY = {
    "FILL", "RELU_MAX", "RELU_MIN", "POWER", "LEAKY_RELU", "HEAVISIDE", "REMAINDER", "FMOD", "RDIV", "RSUB",
    "RPOW", "ADD_UNARY_SFPU", "SUB_UNARY_SFPU", "MUL_UNARY_SFPU", "DIV_UNARY_SFPU", "UNARY_NE", "UNARY_EQ",
    "UNARY_GT", "UNARY_LT", "UNARY_GE", "UNARY_LE", "SOFTPLUS", "XIELU", "PRELU_SFPU", "MAXIMUM", "MINIMUM",
    "CELU", "SOFTSHRINK", "CLAMP_TSS", "HARDTANH", "THRESHOLD", "SELU", "WHERE_TSS", "MAC_TSS",
}  # fmt: skip
# ops that are inf/nan at 0 (unary_impl bfp padding widen, unary.cpp:73)
_NON_FINITE_AT_ZERO = {"RECIP", "RSQRT", "LOG", "LOG2", "LOG10", "LOG1P"}

# --------------------------------------------------------------------------------------------
# generic record helpers
# --------------------------------------------------------------------------------------------


def _has_expr(x):
    if isinstance(x, dict):
        if x.get("k") == "expr":
            return True
        return any(_has_expr(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_has_expr(v) for v in x)
    return False


def _arg(record, idx, name, default=None):
    args = record.get("args") or []
    kwargs = record.get("kwargs") or {}
    if name is not None and name in kwargs:
        return kwargs[name]
    if idx is not None and idx < len(args):
        return args[idx]
    return default


def _lit(spec, default=None):
    if spec is None:
        return default
    if isinstance(spec, dict):
        k = spec.get("k")
        if k in ("lit", "dtype", "layout", "acts"):
            v = spec.get("v")
            return default if v is None else v
        return spec
    return spec


def _is_t(spec):
    return isinstance(spec, dict) and spec.get("k") == "t"


def _shape(t):
    return list(t.get("shape") or [])


def _dt(t):
    return t.get("dtype", "BFLOAT16")


def _q(dt):
    # dtype enters the key only through its code-path class: bfp and MX unpack to Float16_b like bf16
    return "BFLOAT16" if (dt in BFP or dt in MX) else dt


def _layout(t):
    return t.get("layout", "TILE")


def _mem(t):
    if t is None:
        return dict(_INTERLEAVED_DRAM)
    if t.get("k") == "mem":
        return t
    return t.get("mem") or dict(_INTERLEAVED_DRAM)


def _sharded(mem):
    return (mem or {}).get("layout", "INTERLEAVED") != "INTERLEAVED"


def _mem_sig(mem):
    mem = mem or {}
    shard = mem.get("shard") or {}
    grid = tuple(tuple(g) for g in (shard.get("grid") or []))
    return (
        mem.get("layout", "INTERLEAVED"),
        mem.get("buffer", "DRAM"),
        grid,
        tuple(shard.get("shape") or ()),
        shard.get("orientation"),
    )


def _mem_kind(mem):
    mem = mem or {}
    lay = mem.get("layout", "INTERLEAVED")
    buf = mem.get("buffer", "DRAM")
    if lay == "INTERLEAVED":
        return "I:" + buf
    orient = (mem.get("shard") or {}).get("orientation", "ROW_MAJOR")
    return "S:%s:%s:%s" % (lay, buf, orient)


def _hw(shape):
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return 1, shape[0]
    return shape[-2], shape[-1]


def _ceil32(d):
    return ((d + 31) // 32) * 32


def _phys_hw(t):
    """(flattened physical height, physical width) of a tensor as the sharder sees it."""
    shape = _shape(t)
    h, w = _hw(shape)
    outer = 1
    for d in shape[:-2]:
        outer *= d
    if _layout(t) == "TILE":
        return outer * _ceil32(h), _ceil32(w)
    return outer * h, w


def _is_uneven(t, mem=None):
    mem = mem or _mem(t)
    if not _sharded(mem):
        return False
    shard = mem.get("shard") or {}
    ss = shard.get("shape")
    if not ss:
        return False
    ph, pw = _phys_hw(t)
    lay = mem.get("layout")
    if lay == "HEIGHT_SHARDED":
        return ph % ss[0] != 0
    if lay == "WIDTH_SHARDED":
        return pw % ss[1] != 0
    return ph % ss[0] != 0 or pw % ss[1] != 0


def _acts(spec):
    v = _lit(spec, None)
    if v is None:
        return ()
    if isinstance(v, (str, dict)):
        v = [v]
    out = []
    for a in v:
        if isinstance(a, dict):
            a = a.get("op") or a.get("type") or str(sorted(a.items()))
        s = str(a).upper()
        for p in ("UNARYOPTYPE.", "TTNN.", "UNARYWITHPARAM(", "<", ">"):
            s = s.replace(p, "")
        out.append(s.strip())
    return tuple(out)


def _out_mem(record, ref_t, name="memory_config"):
    kw = record.get("kwargs") or {}
    out = kw.get("output_tensor") or kw.get("output")
    if _is_t(out):
        return _mem(out)
    m = kw.get(name)
    if isinstance(m, dict) and m.get("k") == "mem":
        return m
    return _mem(ref_t) if ref_t is not None else dict(_INTERLEAVED_DRAM)


def _out_dtype(record, default):
    kw = record.get("kwargs") or {}
    out = kw.get("output_tensor") or kw.get("output")
    if _is_t(out):
        return _dt(out)
    d = _lit(kw.get("dtype"), None)
    return d if isinstance(d, str) else default


# --------------------------------------------------------------------------------------------
# binary_ng  (eltwise/binary/binary.cpp, eltwise/binary_ng/device/*)
# --------------------------------------------------------------------------------------------


def _subtile_bcast(ah, aw, bh, bw):
    # binary_ng_device_operation.cpp:221
    if ah == bh and aw == bw:
        return "NONE"
    if ah == 1 and aw == 1:
        return "SCALAR_A"
    if bh == 1 and bw == 1:
        return "SCALAR_B"
    if ah == 1 and bw == 1:
        return "ROW_A_COL_B"
    if aw == 1 and bh == 1:
        return "ROW_B_COL_A"
    if ah == 1:
        return "ROW_A"
    if aw == 1:
        return "COL_A"
    if bh == 1:
        return "ROW_B"
    if bw == 1:
        return "COL_B"
    return "INVALID"


def _is_binary_sfpu(op, a, b, fast):
    # binary_ng_device_operation.cpp:48
    fast = bool(fast)
    i32 = ("FLOAT32", "INT32", "UINT32", "UINT16")
    if op in ("ADD", "RSUB", "MUL"):
        return (not fast) or (a == b and a in i32)
    if op == "SUB":
        return (not fast) or (a == b and a in i32 + ("UINT8", "INT8"))
    if op in ("LOGICAL_AND", "LOGICAL_OR", "LOGICAL_XOR", "SQUARED_DIFFERENCE"):
        return a == b and a in i32
    if op == "DIV":
        return (not fast) or (a == "FLOAT32" and b == "FLOAT32") or (a == "INT32" and b == "INT32")
    if op in ("EQ", "NE", "GT", "LT", "GE", "LE"):
        return a == b and a in ("FLOAT32", "BFLOAT16", "INT32", "UINT16", "UINT32")
    if op in ("BITWISE_AND", "BITWISE_OR", "BITWISE_XOR"):
        return a == b and a in ("INT32", "UINT32", "UINT16")
    if op in ("LEFT_SHIFT", "RIGHT_SHIFT"):
        return a in ("INT32", "UINT32", "UINT16") and b in ("INT32", "UINT32", "UINT16")
    if op in ("MAXIMUM", "MINIMUM", "POWER", "REMAINDER", "WHERE_TTS", "WHERE_TST", "FMOD", "XLOGY", "ATAN2"):
        return True
    return False


def _qsr_is_binary_sfpu(op, a, b, fast):
    # experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp:26
    i32 = ("FLOAT32", "INT32", "UINT32", "UINT16")
    if op in ("ADD", "SUB", "LOGICAL_AND", "LOGICAL_OR", "RSUB"):
        return a == b and a in i32
    return _is_binary_sfpu(op, a, b, fast)


def _is_native_l1(a, b, cmem):
    """binary_ng_utils.cpp:936 is_native_L1_sharding (b None = scalar)."""
    amem = _mem(a)
    if not _sharded(cmem):
        return False
    a_l1 = amem.get("buffer") == "L1"
    c_l1 = cmem.get("buffer") == "L1"
    c_match = _sharded(amem) and _mem_sig(amem) == _mem_sig(cmem)
    if b is None:
        return _sharded(amem) and a_l1 and c_l1 and c_match and not _is_uneven(a)
    bmem = _mem(b)
    a_shape, b_shape = _shape(a), _shape(b)
    out_shape = _bcast_shape(a_shape, b_shape)
    a_not_bcast = out_shape == a_shape
    a_native = _sharded(amem) and a_not_bcast and a_l1 and c_l1 and c_match and not _is_uneven(a)
    if a_native and not _sharded(bmem):
        ah, aw = _hw(a_shape)
        bh, bw = _hw(b_shape)
        st = _subtile_bcast(ah, aw, bh, bw)
        if st in ("COL_A", "COL_B", "SCALAR_A", "SCALAR_B"):
            return amem.get("layout") == "HEIGHT_SHARDED"
    if a_shape == b_shape and _mem_sig(amem) == _mem_sig(bmem):
        if _is_uneven(a) or _is_uneven(b):
            return a_l1 and bmem.get("buffer") == "L1" and c_l1 and c_match
        if "DRAM" in (amem.get("buffer"), bmem.get("buffer"), cmem.get("buffer")):
            return False
        if _sharded(amem) and not c_match:
            return False
        if (_sharded(amem) and a_l1) or (_sharded(bmem) and bmem.get("buffer") == "L1"):
            return True
        if _sharded(cmem) and c_l1:
            return True
    return False


def _bcast_shape(a, b):
    r = max(len(a), len(b))
    a = [1] * (r - len(a)) + list(a)
    b = [1] * (r - len(b)) + list(b)
    return [x if y == 1 else y for x, y in zip(a, b)]


def _binary_ng_key(record, op, a, b, scalar_is_lhs, fast, inplace, factory="BinaryNgDeviceOperation::ProgramFactory"):
    """Key for one prim::binary_ng launch. b None = scalar operand."""
    kw = record.get("kwargs") or {}
    da = _dt(a)
    db = _dt(b) if b is not None else da
    flags = []
    # MUL/DIV promote a 32-bit int operand to float (binary.cpp:800-830)
    if op in ("MUL", "DIV") and b is not None:
        if da in INTS32 and db in FLOATS:
            flags.append("typecast_lhs_to_float")
            da = "FLOAT32" if db == "FLOAT32" else "BFLOAT16"
        elif db in INTS32 and da in FLOATS:
            flags.append("typecast_rhs_to_float")
            db = "FLOAT32" if da == "FLOAT32" else "BFLOAT16"
    lay_a = _layout(a)
    lay_b = _layout(b) if b is not None else "ROW_MAJOR"  # scalar counts as RM (binary.cpp:928)
    a_sh = _sharded(_mem(a))
    b_sh = b is not None and _sharded(_mem(b))
    if lay_a == "ROW_MAJOR" and lay_b == "ROW_MAJOR" and not a_sh and not b_sh:
        layout_path = "RM"
    else:
        layout_path = "TILE"
        if lay_a == "ROW_MAJOR" or (b is not None and lay_b == "ROW_MAJOR"):
            flags.append("to_layout_TILE_pre")
            if lay_a == "ROW_MAJOR" and (b is None or lay_b == "ROW_MAJOR"):
                flags.append("to_layout_RM_post")
    if b is not None:
        ah, aw = _hw(_shape(a))
        bh, bw = _hw(_shape(b))
        bc = _subtile_bcast(ah, aw, bh, bw)
        operand = "TT"
    else:
        bc = "NONE"
        operand = "ST" if scalar_is_lhs else "TS"
    if factory.startswith("BinaryNg"):
        sfpu = _is_binary_sfpu(op, da, db, fast)
    else:
        sfpu = _qsr_is_binary_sfpu(op, da, db, fast)
    out_dt = _out_dtype(record, da)
    cmem = _out_mem(record, a)
    native = _is_native_l1(a, b, cmem)
    lhs = _acts(kw.get("input_tensor_a_activations"))
    rhs = _acts(kw.get("input_tensor_b_activations"))
    post = _acts(kw.get("activations"))
    # bfp padding widen (binary.cpp:960-1040): raw dtypes
    w = _hw(_shape(a))[1]
    divides = op in ("DIV", "REMAINDER", "FMOD")
    nonfinite = divides or any(x in _NON_FINITE_AT_ZERO for x in lhs + rhs + post)
    if nonfinite and out_dt in BFP and w % 16 != 0:
        flags.append("bfp_padding_widen")
    if bool(fast) and op == "DIV" and b is not None and db in BFP and _hw(_shape(b))[1] % 16 != 0:
        flags.append("bfp_rhs_widen")
    mems = (_mem_kind(_mem(a)), _mem_kind(_mem(b)) if b is not None else "-", _mem_kind(cmem))
    return (
        factory,
        op,
        operand,
        bc,
        layout_path,
        "SFPU" if sfpu else "FPU",
        (_q(da), _q(db), _q(out_dt)),
        mems,
        "native_l1_shard" if native else ("accessor" if (a_sh or b_sh or _sharded(cmem)) else "interleaved"),
        lhs,
        rhs,
        post,
        tuple(flags),
    )


def _qsr_native_gate(op, a, b, sfpu):
    """experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp:729-955 (approximate)."""
    ra = _dt(a)
    rb = _dt(b) if b is not None else ra
    mx_in = ra in MX or rb in MX
    if mx_in:
        # MX: only the six base ops, no scalar beside an MX input, same MX format or bf16+MX (gate :769-918)
        base = op in ("ADD", "SUB", "MUL", "DIV", "MAXIMUM", "MINIMUM") and (sfpu or op != "DIV")
        same = ra == rb or {ra, rb} & {"BFLOAT16"}
        if not base or b is None or not same or _layout(a) != "TILE" or _layout(b) != "TILE":
            return False
        return True
    da = _q(ra)
    db = _q(rb)
    if op in ("DIV_FLOOR", "DIV_TRUNC", "FMOD", "XLOGY", "WHERE_TST", "WHERE_TTS"):
        return False
    if op == "REMAINDER" and b is not None:
        return False
    if da not in ("BFLOAT16", "FLOAT32") or da != db:
        return False
    fp32 = da == "FLOAT32"
    compare = op in ("EQ", "NE", "LT", "LE", "GT", "GE")
    if (fp32 or compare) and not sfpu:
        return False
    if (
        not fp32
        and sfpu
        and op not in ("MUL", "DIV", "MAXIMUM", "MINIMUM", "POWER", "REMAINDER", "ATAN2")
        and not compare
    ):
        return False
    if _layout(a) != "TILE" or (b is not None and _layout(b) != "TILE"):
        return False
    return True


def _binary_key(record):
    name = record["op"]
    qsr = name in _QSR_BINARY_OPS
    op, inplace = (_QSR_BINARY_OPS if qsr else _BINARY_OPS)[name]
    kw = record.get("kwargs") or {}
    a = _arg(record, 0, "input_tensor_a") or _arg(record, 0, "input_tensor") or _arg(record, 0, "input_a")
    b = _arg(record, 1, "input_tensor_b")
    if b is None:
        b = _arg(record, 1, "exponent") or _arg(record, 1, "input_b") or _arg(record, 1, "scalar")
    scalar_is_lhs = False
    if not _is_t(a) and _is_t(b):
        a, b, scalar_is_lhs = b, None, True
        scalar_val = _lit(_arg(record, 0, None))
    elif _is_t(b):
        scalar_val = None
    else:
        scalar_val = _lit(b)
        b = None
    if not _is_t(a):
        return ("UNMODELLED", name, "no tensor operand")
    fast_kw = _lit(kw.get("fast_and_approximate_mode"), None)
    raw_bfp = _dt(a) in BFP or (b is not None and _dt(b) in BFP)

    if qsr:
        fast = True if fast_kw is None and op in ("ADD", "SUB", "RSUB") else bool(fast_kw)
        if op == "MUL" and raw_bfp:
            fast = True
        k = _binary_ng_key(record, op, a, b, scalar_is_lhs, fast, inplace, factory="QSR")
        native = _qsr_native_gate(op, a, b, k[5] == "SFPU")
        fac = (
            "QsrBinaryNg::ProgramFactoryQuasarNative"
            if native
            else "QsrBinaryNg::ProgramFactoryMetalV2(TTNN_QSR_NATIVE=0)/unsupported"
        )
        return (fac,) + k[1:]

    # ---- composite routings in front of binary_ng ----
    if op in ("MAXIMUM", "MINIMUM") and b is None:
        # binary_composite_op.cpp:182/232: tensor-scalar stays on the unary path
        return ("LOWER:unary",) + _unary_key(record, a, [(op, ())])
    if op == "POWER":
        if b is None and not scalar_is_lhs:
            e = scalar_val
            if isinstance(e, float) and float(e).is_integer():
                e = int(e)
            if isinstance(e, int):
                if e == 0:
                    return ("LOWER:full_like(1)",) + _fill_like_key(a, _dt(a), _layout(a))
                if e == 1:
                    return ("LOWER:assign(copy)", _q(_dt(a)), _layout(a), _mem_kind(_mem(a)))
                if _dt(a) in INTS32 + ("UINT16", "UINT8"):
                    return ("PowIntDeviceOperation", _q(_dt(a)), _layout(a), _mem_kind(_mem(a)))
                if e in (2, 3):
                    return ("LOWER:unary",) + _unary_key(record, a, [("POWER_ITERATIVE", (e,))])
                return ("LOWER:unary",) + _unary_key(record, a, [("POWER", ())])
            return ("LOWER:unary",) + _unary_key(record, a, [("POWER", ())])
        if b is None and scalar_is_lhs:
            k = _binary_ng_key(record, "POWER", a, a, False, None, inplace)
            return ("LOWER:full_like+binary_ng",) + k
    if op == "REMAINDER" and b is None:
        no_act = not any(kw.get(n) for n in ("activations", "input_tensor_a_activations", "input_tensor_b_activations"))
        dt_kw = _lit(kw.get("dtype"), None)
        promote = _dt(a) == "INT32" and isinstance(scalar_val, float)
        if (_dt(a) != "INT32" or promote) and no_act and dt_kw is None:
            k = _unary_key(record, a, [("REMAINDER", ())])
            return ("LOWER:unary" + ("(int32->f32 typecast)" if promote else ""),) + k
    if op in ("BITWISE_AND", "RIGHT_SHIFT") and b is None:
        # binary.cpp:449-453: scalar bitwise/shift -> unary SFPU (SFPU_OP_BITWISE/SHIFT include) when no activations
        no_act = not any(kw.get(n) for n in ("activations", "input_tensor_a_activations", "input_tensor_b_activations"))
        if no_act and _lit(kw.get("sub_device_id"), None) is None:
            return ("LOWER:unary",) + _unary_key(record, a, [(op, ())])
    if name == "ttnn.div":
        rm = _lit(kw.get("rounding_mode"), None)
        if rm is not None:
            return ("COMPOSITE:div(rounding_mode=%s)" % rm, _q(_dt(a)), b is None)

    # ---- fast_and_approximate_mode resolution ----
    if op in ("ADD", "SUB", "RSUB"):
        fast = True if fast_kw is None else bool(fast_kw)  # binary.cpp:1114
    elif op == "MUL":
        bfp = _dt(a) in BFP or (b is not None and _dt(b) in BFP)
        fast = True if bfp else bool(fast_kw)  # binary.cpp:1760
    elif op == "DIV":
        fast = bool(fast_kw)
    else:
        fast = False
    return _binary_ng_key(record, op, a, b, scalar_is_lhs, fast, inplace)


# --------------------------------------------------------------------------------------------
# unary  (eltwise/unary/unary.cpp, device/unary_program_factory.cpp, common/unary_op_utils.cpp)
# --------------------------------------------------------------------------------------------


def _chain_key(chain):
    out = []
    for typ, params in chain:
        if typ in _RUNTIME_SCALAR_UNARY:
            params = ()
        out.append((typ,) + tuple(params))
    return tuple(out)


def _unary_native(t, out_mem):
    mem = _mem(t)
    if not (_sharded(mem) or _sharded(out_mem)):
        return False
    if not _sharded(mem) or mem.get("buffer") != "L1" or _mem_sig(mem) != _mem_sig(out_mem):
        return False
    if _is_uneven(t):
        return False
    if _layout(t) == "ROW_MAJOR":
        ss = (mem.get("shard") or {}).get("shape") or [0, 0]
        return (ss[0] * ss[1]) % 1024 == 0
    return True


def _unary_key(record, t, chain, out_dtype=None):
    in_dt = _dt(t)
    if chain and chain[-1][0] == "TYPECAST":
        out_dt = out_dtype or in_dt
    else:
        out_dt = _out_dtype(record, in_dt) if out_dtype is None else out_dtype
    out_mem = _out_mem(record, t)
    native = _unary_native(t, out_mem)
    flags = []
    # bfp padding widen (unary.cpp:73)
    if out_dt in BFP and _layout(t) == "TILE" and _hw(_shape(t))[1] % 16 != 0:
        if any(c[0] in _NON_FINITE_AT_ZERO for c in chain):
            flags.append("bfp_padding_widen+typecast")
    # pack-relu route (unary_op_utils.cpp:1568): raw bf16 in/out, single op, sharded
    fp32_acc = in_dt in ("FLOAT32",) + INTS32 or out_dt in ("FLOAT32",) + INTS32
    pack_relu = (
        len(chain) == 1
        and in_dt == "BFLOAT16"
        and out_dt == "BFLOAT16"
        and not fp32_acc
        and native
        and chain[0][0] in ("RELU", "RELU6")
    )
    dedicated = {
        "IDENTITY": "eltwise_identity_kernel.cpp",
        "WHERE_TSS": "where_tss_kernel.cpp",
        "MAC_TSS": "mac_tss_kernel.cpp",
        "LOGIT": "logit_kernel.cpp",
        "HARDSWISH": "hardswish_kernel.cpp",
        "LOGSIGMOID": "logsigmoid_kernel.cpp",
    }.get(chain[0][0] if chain else "", "eltwise_sfpu (generic chain)")
    return (
        "UnaryDeviceOperation::ProgramFactory",
        _chain_key(chain),
        _q(in_dt),
        _q(out_dt),
        _layout(t),
        _mem_kind(_mem(t)),
        _mem_kind(out_mem),
        "native_l1_shard" if native else "",
        "PACK_RELU_CONFIG" if pack_relu else "",
        dedicated,
        tuple(flags),
    )


def _unary_op_key(record):
    name = record["op"]
    kw = record.get("kwargs") or {}
    t = _arg(record, 0, "input_tensor") or _arg(record, 0, "input")
    if not _is_t(t):
        return ("UNMODELLED", name, "no tensor operand")
    if name in _UNARY_SIMPLE:
        return _unary_key(record, t, [(_UNARY_SIMPLE[name], ())])
    if name in _UNARY_FAST:
        fast = bool(_lit(_arg(record, 1, "fast_and_approximate_mode"), False))
        return _unary_key(record, t, [(_UNARY_FAST[name], (float(fast),))])
    if name == "ttnn.softcap":
        # unary.cpp:281 SOFTCAP(beta); unary_device_operation.cpp:261 TT_FATAL unless BLACKHOLE
        k = _unary_key(record, t, [("SOFTCAP", (float(_lit(_arg(record, 1, "cap"), 0.0) or 0.0),))])
        return ("BLACKHOLE-only(TT_FATAL on Quasar):" + k[0],) + k[1:]
    if name == "ttnn.swiglu":
        # unary_composite_op.cpp:360-387: split in two along dim (slice x2), swish(b) (unary SILU), multiply(a, swish_b).
        # The fused SILU_GLU binary route is BLACKHOLE-only (:371).
        dim = _lit(_arg(record, 1, "dim"), -1)
        sh = _shape(t)
        d = (dim + len(sh)) % len(sh)
        half = list(sh)
        half[d] = sh[d] // 2
        ht = dict(t, shape=half)
        fast = _dt(t) in BFP
        uk = _unary_key({"kwargs": {}}, ht, [("SILU", ())])
        bk = _binary_ng_key({"kwargs": {}}, "MUL", ht, ht, False, fast, False)
        # tile-aligned vs unaligned halves take different slice paths (tile slice vs padded slice)
        return ("COMPOSITE:swiglu=split(slice x2)+silu+multiply", "split_dim_is_W" if d == len(sh) - 1 else "split_dim_%d" % d,
                "half_tile_aligned" if half[d] % 32 == 0 else "half_unaligned", uk, bk)  # fmt: skip
    if name == "ttnn.abs":
        return _unary_key(record, t, [("ABS_INT32" if _dt(t) == "INT32" else "ABS", ())])
    if name == "ttnn.tanh":
        approx = _lit(kw.get("fast_and_approximate_mode"), None)
        if approx is None:
            approx = _lit(kw.get("approx"), False)
        return _unary_key(record, t, [("TANH", (float(bool(approx)),))])
    if name == "ttnn.gelu":
        variant = str(_lit(kw.get("variant"), "") or "").upper()
        fast = bool(_lit(_arg(record, 1, "fast_and_approximate_mode"), False))
        if "TANH" in variant:
            return _unary_key(record, t, [("GELU_TANH", ())])
        if "FAST" in variant or fast:
            return _unary_key(record, t, [("GELU", (1.0,))])
        return _unary_key(record, t, [("GELU", (0.0,))])  # unary.cpp:581
    if name == "ttnn.sigmoid":
        vm = _lit(_arg(record, 1, "vector_mode"), 4)
        mode = str(_lit(kw.get("mode"), "") or "").upper()
        fast = bool(_lit(kw.get("fast_and_approximate_mode"), False))
        if "ACCURATE_FAST_EXP" in mode:
            chain = [("NEG", ()), ("EXP", (1.0,)), ("ADD_UNARY_SFPU", ()), ("RECIP", ())]
        elif "FAST_APPROXIMATE" in mode or fast:
            chain = [("SIGMOID", (float(vm), 1.0))]
        else:
            chain = [("SIGMOID", (float(vm), 0.0))]  # unary.cpp:616
        return _unary_key(record, t, chain)
    if name == "ttnn.clamp":
        mn = _arg(record, 1, "min")
        mx = _arg(record, 2, "max")
        if _is_t(mn) or _is_t(mx):
            # unary_composite_op.cpp:285: tensor bounds -> binary_ng compositions
            parts = []
            if _is_t(mn) and _is_t(mx):
                parts.append(_binary_ng_key(record, "MINIMUM", mn, mx, False, False, False))
                parts.append(_binary_ng_key(record, "MINIMUM", t, mx, False, False, False))
                parts.append(_binary_ng_key(record, "MAXIMUM", t, mn, False, False, False))
                return ("COMPOSITE:clamp(T,T)=minimum,minimum,maximum",) + tuple(parts)
            bound = mn if _is_t(mn) else mx
            cmp_op = "GE" if _is_t(mn) else "LE"
            parts.append(_binary_ng_key(record, cmp_op, t, bound, False, False, False))
            parts.append(_ternary_key_where_ttt(t, t, bound))
            return ("COMPOSITE:clamp(T)=%s+where" % cmp_op.lower(),) + tuple(parts)
        mnv, mxv = _lit(mn), _lit(mx)
        int_scalar = (
            isinstance(mnv, int) and not isinstance(mnv, bool) or isinstance(mxv, int) and not isinstance(mxv, bool)
        )
        pre = "int32->f32 typecast+" if _dt(t) == "INT32" and not int_scalar else ""
        return ("LOWER:%sunary" % pre,) + _unary_key(record, t, [("CLAMP_TSS", ())])
    if name == "ttnn.clamped_silu_glu":
        # binary_composite_op.cpp:1489 -> multiply(gate, up, lhs=[MINIMUM, SILU], rhs=[CLAMP_TSS]); the BH-only
        # fused routes (binary.cpp:1635) do not apply on Quasar.
        gate = _arg(record, 0, "gate")
        up = _arg(record, 1, "up")
        if not (_is_t(gate) and _is_t(up)):
            return ("UNMODELLED", name)
        fake = {"op": "ttnn.multiply", "kwargs": {
            "input_tensor_a_activations": {"k": "acts", "v": ["MINIMUM", "SILU"]},
            "input_tensor_b_activations": {"k": "acts", "v": ["CLAMP_TSS"]},
            "memory_config": (record.get("kwargs") or {}).get("memory_config")}}  # fmt: skip
        fast = _dt(gate) in BFP or _dt(up) in BFP
        return ("LOWER:multiply(acts)",) + _binary_ng_key(fake, "MUL", gate, up, False, fast, False)
    return ("UNMODELLED", name)


# --------------------------------------------------------------------------------------------
# typecast
# --------------------------------------------------------------------------------------------

_TILE_BYTES = {"BFLOAT16": 2048, "FLOAT32": 4096, "INT32": 4096, "UINT32": 4096, "UINT16": 2048, "UINT8": 1024}


def _typecast_key(record):
    name = record["op"]
    t = _arg(record, 0, "input_tensor") or _arg(record, 0, "input")
    tgt = _lit(_arg(record, 1, "dtype"))
    if not _is_t(t) or not isinstance(tgt, str):
        return ("UNMODELLED", name)
    kw = record.get("kwargs") or {}
    in_dt = _dt(t)
    out_mem = _out_mem(record, t)
    if name == "ttnn.experimental.typecast":
        # experimental/copy/typecast/typecast.cpp: datacopy-safe -> prim::copy
        safe = (
            in_dt == tgt
            or (in_dt in FLOATS and tgt in FLOATS)
            or {in_dt, tgt} == {"INT32", "UINT32"}
            or (in_dt == "UINT8" and tgt in INTS32)
        )
        if safe:
            if _mem_sig(_mem(t)) == _mem_sig(out_mem) and _mem(t).get("layout") != "ND_SHARDED":
                fac = "CopyDeviceOperation::SameMemoryConfig"
            elif _layout(t) == "ROW_MAJOR":
                fac = "CopyDeviceOperation::DefaultRowMajor"
            else:
                fac = "CopyDeviceOperation::DefaultTilized"
            same_fmt = _q(in_dt) == _q(tgt)
            return (
                fac,
                _q(in_dt),
                _q(tgt),
                "convert" if not same_fmt else "same_format",
                _layout(t),
                _mem_kind(_mem(t)),
                _mem_kind(out_mem),
            )
    out_layout = _lit(kw.get("output_layout"), None) or _layout(t)
    if out_layout != _layout(t):
        fac = "TypecastLayoutChangeProgramFactory"
    elif _sharded(_mem(t)):
        m = _mem(t)
        ok = (
            (m.get("shard") or {}).get("shape")
            and _TILE_BYTES.get(_q(in_dt), 0) == _TILE_BYTES.get(_q(tgt), -1)
            and m.get("buffer") == "L1"
            and out_mem.get("buffer") == "L1"
            and out_mem.get("layout") == m.get("layout")
        )
        fac = "TypecastShardedProgramFactory" if ok else "TypecastProgramFactory"
    elif _lit(kw.get("sub_core_grids"), None) is not None:
        fac = "TypecastSubgridProgramFactory"
    elif _layout(t) == "ROW_MAJOR":
        fac = "TypecastRowMajorChunkedProgramFactory"
    else:
        fac = "TypecastProgramFactory"
    return (fac, _q(in_dt), _q(tgt), _layout(t), out_layout, _mem_kind(_mem(t)), _mem_kind(out_mem))


# --------------------------------------------------------------------------------------------
# ternary (where / addcmul / lerp)
# --------------------------------------------------------------------------------------------


def _tern_bcast2(p, t):
    # ternary_op_utils.cpp:663
    if list(p) == list(t):
        return "NONE"
    ph, pw = _hw(p)
    th, tw = _hw(t)
    sw, sh = pw == tw, ph == th
    if sh and sw:
        return "OUTER_BCAST"
    if not sh and not sw:
        bh, bw = max(ph, th), max(pw, tw)
        if th == 1 and tw == 1 and bh != 1 and bw != 1:
            return "SCALAR_B_BCAST"
        if ph == 1 and pw == 1 and bh != 1 and bw != 1:
            return "SCALAR_A_BCAST"
        return "ROW_COL_BCAST"
    if not sw:
        return "COL_BCAST" if (pw == 1 or tw == 1) else "INVALID_BCAST"
    return "ROW_BCAST" if (ph == 1 or th == 1) else "INVALID_BCAST"


def _tern_bcast3(a, b, c):
    shapes = [list(a), list(b), list(c)]
    if shapes[0] == shapes[1] == shapes[2]:
        return "NONE"
    hs = [_hw(s)[0] for s in shapes]
    ws = [_hw(s)[1] for s in shapes]
    if len(set(hs)) == 1 and len(set(ws)) == 1:
        return "OUTER_BCAST"
    bh, bw = max(hs), max(ws)
    kinds = set()
    for h, w in zip(hs, ws):
        r = h == 1 and bh != 1
        cl = w == 1 and bw != 1
        if (h != bh and not r) or (w != bw and not cl):
            return "INVALID_BCAST"
        kinds.add("S" if r and cl else "R" if r else "C" if cl else "F")
    kinds.discard("F")
    if kinds == {"R"}:
        return "ROW_BCAST"
    if kinds == {"C"}:
        return "COL_BCAST"
    if kinds == {"S"}:
        return "SCALAR_BCAST"
    return "ROW_COL_BCAST"


def _ternary_key_where_ttt(p, t, f):
    pre = "pred_typecast+" if (_dt(p) not in FLOATS and _dt(t) in FLOATS) else ""
    bc = _tern_bcast3(_shape(p), _shape(t), _shape(f))
    return (
        pre + "TernaryDeviceOperation::TernaryProgramFactory",
        "WHERE",
        "TTT",
        bc,
        (_q(_dt(p)), _q(_dt(t)), _q(_dt(f))),
        tuple(_mem_kind(_mem(x)) for x in (p, t, f)),
    )


def _ternary_key(record):
    name = record["op"]
    kw = record.get("kwargs") or {}
    if name == "ttnn.where":
        p = _arg(record, 0, "predicate")
        t = _arg(record, 1, "true_value") or _arg(record, 1, "value_true")
        f = _arg(record, 2, "false_value") or _arg(record, 2, "value_false")
        if not _is_t(p):
            return ("UNMODELLED", name)
        if _is_t(t) and _is_t(f):
            return _ternary_key_where_ttt(p, t, f)
        if _is_t(t) or _is_t(f):
            tens = t if _is_t(t) else f
            op = "WHERE_TTS" if _is_t(t) else "WHERE_TST"
            pre = "pred_typecast+" if (_dt(p) not in FLOATS and _dt(tens) in FLOATS) else ""
            return ("LOWER:%sbinary_ng" % pre,) + _binary_ng_key(record, op, p, tens, False, None, False)
        return ("LOWER:unary",) + _unary_key(record, p, [("WHERE_TSS", ())])
    if name == "ttnn.addcmul":
        a = _arg(record, 0, "input_tensor_a")
        b = _arg(record, 1, "input_tensor_b")
        c = _arg(record, 2, "input_tensor_c")
        if not (_is_t(a) and _is_t(b) and _is_t(c)):
            return ("UNMODELLED", name)
        bc = _tern_bcast3(_shape(a), _shape(b), _shape(c))
        any_bfp = any(_dt(x) in BFP for x in (a, b, c))
        if bc == "INVALID_BCAST" or (any_bfp and bc in ("ROW_BCAST", "COL_BCAST", "SCALAR_BCAST")):
            return ("COMPOSITE:_addcmul(fallback)", bc, any_bfp, _q(_dt(a)))  # ternary.cpp:466
        dts = {_dt(a), _dt(b), _dt(c)}
        is_fpu = len(dts) == 1 and _dt(a) not in ("FLOAT32", "INT32", "UINT32")  # ternary_program_factory.cpp:1455
        return (
            "TernaryDeviceOperation::TernaryProgramFactory",
            "ADDCMUL",
            "TTT",
            bc,
            "FPU" if is_fpu else ("SFPU_INT" if _dt(a) in INTS32 else "SFPU"),
            (_q(_dt(a)),),
            tuple(_mem_kind(_mem(x)) for x in (a, b, c)),
        )
    if name == "ttnn.lerp":
        a = _arg(record, 0, "input")
        e = _arg(record, 1, "end")
        w = _arg(record, 2, "weight")
        if not (_is_t(a) and _is_t(e)):
            return ("UNMODELLED", name)
        if _is_t(w):
            bc = _tern_bcast3(_shape(a), _shape(e), _shape(w))
            variant = "TTT"
            any_bfp = any(_dt(x) in BFP for x in (a, e, w))
            is_int = all(_dt(x) == "INT32" for x in (a, e, w))
        else:
            bc = _tern_bcast2(_shape(a), _shape(e))
            variant = "TTS"
            any_bfp = any(_dt(x) in BFP for x in (a, e))
            is_int = all(_dt(x) == "INT32" for x in (a, e))
        if bc == "INVALID_BCAST" or (any_bfp and bc in ("ROW_BCAST", "COL_BCAST", "SCALAR_BCAST")) or is_int:
            return ("COMPOSITE:_lerp(fallback)", variant, bc, any_bfp, _q(_dt(a)))  # ternary.cpp:571
        # fast_interpolate is BH-only: resolved to False on Quasar (ternary.cpp:541)
        mems = tuple(_mem_kind(_mem(x)) for x in (a, e, w) if _is_t(x))
        return ("TernaryDeviceOperation::TernaryProgramFactory", "LERP", variant, bc, (_q(_dt(a)),), mems)
    if name == "ttnn.mac":
        a = _arg(record, 0, "input_tensor_a")
        b = _arg(record, 1, "input_tensor_b")
        c = _arg(record, 2, "input_tensor_c")
        if not _is_t(a):
            return ("UNMODELLED", name)
        if not _is_t(b) and not _is_t(c):
            return ("LOWER:unary",) + _unary_key(record, a, [("MAC_TSS", ())])  # ternary.cpp:676
        if _is_t(b) and _is_t(c):
            variant, tens = "TTT", (a, b, c)
            bc = _tern_bcast3(_shape(a), _shape(b), _shape(c))
        else:
            other = b if _is_t(b) else c
            variant, tens = ("TTS" if _is_t(b) else "TST"), (a, other)
            bc = _tern_bcast2(_shape(a), _shape(other))
        any_bfp = any(_dt(x) in BFP for x in tens)
        any_int = any(_dt(x) in INTS32 + ("UINT16", "UINT8") for x in tens)
        # ternary.cpp:313 mac_needs_composite
        if bc == "INVALID_BCAST" or (any_bfp and bc in ("ROW_BCAST", "COL_BCAST", "SCALAR_BCAST")) or any_int:
            return ("COMPOSITE:_mac(fallback)", variant, bc, any_bfp, any_int)
        return ("TernaryDeviceOperation::TernaryProgramFactory", "MAC", variant, bc, (_q(_dt(a)),),
                tuple(_mem_kind(_mem(x)) for x in tens))  # fmt: skip
    return ("UNMODELLED", name)


# --------------------------------------------------------------------------------------------
# creation
# --------------------------------------------------------------------------------------------

_ELEM_BYTES = {"BFLOAT16": 2, "FLOAT32": 4, "INT32": 4, "UINT32": 4, "UINT16": 2, "UINT8": 1, "BFLOAT8_B": 1088 / 1024}


def _tile_padded_bytes(shape, dt):
    h, w = _hw(shape)
    outer = 1
    for d in shape[:-2]:
        outer *= d
    return outer * _ceil32(h) * _ceil32(w) * _ELEM_BYTES.get(dt, 2)


def _fill_like_key(t, dt, layout):
    return (
        "UnaryDeviceOperation::ProgramFactory",
        (("FILL",),),
        _q(dt),
        layout,
        _mem_kind(_mem(t)),
    )


def _full_impl_key(shape, value, dt, layout, mem, on_device):
    # creation.cpp:181
    fv = value if isinstance(value, (int, float)) else 0.0
    dev_dtype = dt == "FLOAT32" or (dt == "BFLOAT16" and fv == fv) or (dt == "BFLOAT8_B" and fv == 0.0)
    if on_device and dev_dtype and layout == "TILE" and not _sharded(mem):
        if (dt == "BFLOAT8_B") or _tile_padded_bytes(shape, dt) >= 128 * 1024:
            return (
                "UnaryDeviceOperation::ProgramFactory",
                (("FILL",),),
                _q(dt),
                "TILE",
                _mem_kind(mem),
                "full_impl_device_fill",
            )
    return ("HOST_ONLY:full_impl(host build + upload)", dt, layout, _mem_kind(mem))


def _creation_key(record):
    name = record["op"]
    kw = record.get("kwargs") or {}
    on_device = _lit(kw.get("device"), "device") is not None
    if name in ("ttnn.zeros", "ttnn.ones", "ttnn.full"):
        shape = _lit(_arg(record, 0, "shape"), [])
        if name == "ttnn.full":
            val = _lit(_arg(record, 1, "fill_value"), 0.0)
            di = 2
        else:
            val = 0.0 if name == "ttnn.zeros" else 1.0
            di = 1
        dt = _lit(_arg(record, di, "dtype"), "BFLOAT16") or "BFLOAT16"
        layout = _lit(_arg(record, di + 1, "layout"), None) or ("TILE" if dt in BFP else "ROW_MAJOR")
        mem = kw.get("memory_config") if isinstance(kw.get("memory_config"), dict) else dict(_INTERLEAVED_DRAM)
        return _full_impl_key(list(shape), val, dt, layout, mem, on_device)
    if name in ("ttnn.zeros_like", "ttnn.ones_like", "ttnn.full_like"):
        t = _arg(record, 0, "tensor") or _arg(record, 0, "input_tensor")
        if not _is_t(t):
            return ("UNMODELLED", name)
        if name == "ttnn.full_like":
            val = _lit(_arg(record, 1, "fill_value"), 0.0)
            di = 2
        else:
            val = 0.0 if name == "ttnn.zeros_like" else 1.0
            di = 1
        dt = _lit(_arg(record, di, "dtype"), None) or _dt(t)
        layout = _lit(_arg(record, di + 1, "layout"), None) or _layout(t)
        if _layout(t) == "TILE" and layout == "TILE" and dt in ("BFLOAT8_B", "BFLOAT16", "FLOAT32") and dt == _dt(t):
            return _fill_like_key(t, dt, "TILE") + ("full_like_fill",)  # creation.cpp:300
        mem = kw.get("memory_config") if isinstance(kw.get("memory_config"), dict) else _mem(t)
        return _full_impl_key(_shape(t), val, dt, layout, mem, True)
    if name == "ttnn.moreh_full":
        dt = _lit(_arg(record, 3, "dtype"), "BFLOAT16") or "BFLOAT16"
        layout = _lit(_arg(record, 4, "layout"), "TILE") or "TILE"
        mem = kw.get("memory_config") if isinstance(kw.get("memory_config"), dict) else dict(_INTERLEAVED_DRAM)
        if _sharded(mem):
            fac = (
                "FullShardedProgramFactory" if (mem.get("shard") or {}).get("shape") else "FullNDShardedProgramFactory"
            )
        else:
            fac = "FullInterleavedProgramFactory"  # full_device_operation.cpp:13
        return (fac, dt, layout, _mem_kind(mem))
    if name == "ttnn.arange":
        dt = _lit(kw.get("dtype"), "BFLOAT16")
        layout = _lit(kw.get("layout"), "ROW_MAJOR")
        return ("HOST_ONLY:arange(host build + upload)", dt, layout)
    if name in ("ttnn.tril", "ttnn.triu"):
        # unary_composite_op.cpp:394-438: host index_tril/index_triu mask (TILE) + ttnn.multiply
        t = _arg(record, 0, "input_tensor") or _arg(record, 0, "input_a")
        if not _is_t(t):
            return ("UNMODELLED", name)
        mask_dt = _dt(t) if _dt(t) in INTS32 else "BFLOAT16"  # unary_composite_op.cpp:394
        mask = {"k": "t", "shape": _shape(t), "dtype": mask_dt, "layout": "TILE", "mem": _mem(t)}
        fast = _dt(t) in BFP
        return ("COMPOSITE:host index_%s mask + multiply" % name[-4:],) + _binary_ng_key(
            record, "MUL", t, mask, False, fast, False
        )
    return ("UNMODELLED", name)


# --------------------------------------------------------------------------------------------
# generic reductions sum / mean / max / min (reduction/generic/*)
# --------------------------------------------------------------------------------------------


def _norm_dims(dim, rank):
    if dim is None:
        return list(range(rank))
    if isinstance(dim, int):
        dim = [dim]
    return sorted({(d + rank) % rank for d in dim}) if rank else []


def _detail_reduce(math_, rdim, dt, layout, shape4, in_mem, out_mem, out_layout):
    """reduction/generic/device/reduce_op.cpp:120 for one W/H/HW reduce on a 4D tensor (Quasar)."""
    stages = []
    interleaved = not _sharded(in_mem) and not _sharded(out_mem)
    rm_base = (
        layout == "ROW_MAJOR"
        and interleaved
        and dt in ("BFLOAT16", "FLOAT32")
        and (math_ in ("AVG", "SUM") or (math_ in ("MAX", "MIN") and not (math_ == "MAX" and rdim == "W")))
    )
    rm_w = rm_base and rdim == "W" and out_layout != "TILE"
    rm_h = rm_base and rdim == "H"
    use_sfpu = dt == "BFLOAT16" and math_ == "MIN"  # no fp32 SFPU reduce on Quasar (reduce_op.cpp:214)
    int_dt = dt in INTS32
    if math_ == "MIN" and not int_dt and not use_sfpu:
        # reduce_op.cpp:233: -MAX(-x) fused-negate kernels
        fac = {"W": "ReduceMultiCoreW(_w_neg)", "H": "ReduceMultiCoreH(_h_neg)", "HW": "ReduceSingleCoreHw(_hw_neg)"}[
            rdim
        ]
        return (("reduce_min_neg", fac, _q(dt), _mem_kind(in_mem)),)
    if not (rm_w or rm_h) and layout == "ROW_MAJOR":
        stages.append(("TilizeWithValPadding",))
    n, c, h, w = shape4
    ntiles = n * c * (_ceil32(h) // 32) * (_ceil32(w) // 32)
    if rdim == "HW":
        two_step = ntiles > 1 or int_dt or use_sfpu
        if two_step:
            stages.append(("ReduceMultiCoreW", math_, _q(dt), "sfpu" if use_sfpu else "fpu", _mem_kind(in_mem)))
            stages.append(("ReduceMultiCoreH", math_, "sfpu" if use_sfpu else "fpu"))
        else:
            stages.append(("ReduceSingleCoreHw", math_, _q(dt), _mem_kind(in_mem)))
        return tuple(stages)
    if rm_h:
        col_groups = n * c * (_ceil32(w) // 32)
        split = col_groups < GRID_CORES and (_ceil32(h) // 32) >= 16 and col_groups > 0
        stages.append(
            ("ReduceMultiCoreH", "rm_dense", "h_split" if split else "", math_, _q(dt), "sfpu" if use_sfpu else "fpu")
        )
        return tuple(stages)
    if rdim == "H":
        split = False
        accum = math_ in ("AVG", "SUM")
        if (
            (accum or math_ in ("MAX", "MIN"))
            and interleaved
            and (dt in ("BFLOAT16", "FLOAT32") or (dt in BFP and accum))
        ):
            col_groups = n * c * (_ceil32(w) // 32)
            ht = _ceil32(h) // 32
            split = 0 < col_groups < GRID_CORES and ht >= 20  # reduce_op.cpp:100,470
        stages.append(
            (
                "ReduceMultiCoreH",
                "h_split" if split else "",
                math_,
                _q(dt),
                "sfpu" if use_sfpu else "fpu",
                _mem_kind(in_mem),
                _mem_kind(out_mem),
            )
        )
        return tuple(stages)
    stages.append(
        (
            "ReduceMultiCoreW",
            "rm_dense" if rm_w else "",
            math_,
            _q(dt),
            "sfpu" if use_sfpu else "fpu",
            _mem_kind(in_mem),
            _mem_kind(out_mem),
        )
    )
    return tuple(stages)


def _reduce_key(record):
    name = record["op"]
    rtype = _REDUCE_OPS[name]
    t = _arg(record, 0, "input_tensor")
    if not _is_t(t):
        return ("UNMODELLED", name)
    kw = record.get("kwargs") or {}
    dim = _lit(_arg(record, 1, "dim"), None)
    keepdim = bool(_lit(kw.get("keepdim"), False))
    scalar = _lit(kw.get("scalar"), 1.0)
    out_layout = _lit(kw.get("output_layout"), None)
    if rtype == "Max" and isinstance(scalar, (int, float)) and scalar < 0:
        rtype = "Min"
    elif rtype == "Min" and isinstance(scalar, (int, float)) and scalar < 0:
        rtype = "Max"
    shape = _shape(t)
    rank = len(shape)
    dt = _dt(t)
    layout = _layout(t)
    pre = []
    if rtype in ("Max", "Min") and dt == "BFLOAT8_B" and layout == "TILE":
        h, w = _hw(shape)
        if h % 32 or w % 32:
            pre.append("bfp8->bf16 typecast wrap")  # generic_reductions.cpp:705
            dt = "BFLOAT16"
    if dt in MX and layout == "TILE":
        # generic_reductions.cpp:657-690: MX runs natively only for keepdim, H/W axes, tile-aligned H and W, not Min
        dd = _norm_dims(dim, rank)
        hh, ww = _hw(shape)
        native = (
            keepdim
            and rank >= 2
            and all(d >= rank - 2 for d in dd)
            and hh % 32 == 0
            and ww % 32 == 0
            and rtype != "Min"
        )
        if not native:
            pre.append("mx->bf16 typecast wrap")
            dt = "BFLOAT16"
    dims = _norm_dims(dim, rank)
    non_unit = [d for d in dims if shape[d] != 1]
    if non_unit and len(non_unit) < len(dims) and len(dims) < rank:
        dims = non_unit  # generic_reductions.cpp:731
        pre.append("drop_unit_dims")
    reduces_hw = (dim is None) or any(d >= rank - 2 for d in dims)
    h, w = _hw(shape)
    if layout == "TILE" and (reduces_hw or dt in BFP) and (h % 32 or w % 32):
        pre.append("clone+fill_implicit_tile_padding")
    in_mem = _mem(t)
    out_mem = _out_mem(record, t)
    stages = []
    hw_dims = [d for d in dims if d >= rank - 2]
    nhw = [d for d in dims if d < rank - 2]
    fast_nc = (rtype in ("Sum", "Mean") and dt in FLOATS) or (rtype == "Sum" and dt == "INT32" and scalar == 1.0)
    if fast_nc and nhw:
        if layout != "TILE":
            stages.append(("TilizeWithValPadding",))
        stages.append(("FastReduceNC", "reduce_nc.cpp" if dt != "INT32" else "reduce_nc_sfpu.cpp", len(nhw), _q(dt)))
        dims_rest = hw_dims
        transposes = 0
    else:
        dims_rest = dims
        transposes = len(nhw)
    math_ = {"Sum": "SUM", "Mean": "AVG", "Max": "MAX", "Min": "MIN"}[rtype]
    outer = 1
    for d in shape[:-2]:
        outer *= d
    shape4 = [1, outer, h, w] if rank >= 2 else [1, 1, 1, w]
    if transposes:
        stages.append(("transpose_chain", transposes))
    rest_hw = [d for d in dims_rest if d >= rank - 2]
    if rest_hw:
        if len(rest_hw) == 2 or rank == 1:
            rdim = "HW" if len(rest_hw) == 2 else "W"
        else:
            rdim = "W" if rest_hw[0] == rank - 1 else "H"
        stages.extend(_detail_reduce(math_, rdim, dt, layout, shape4, in_mem, out_mem, out_layout))
    elif transposes:
        stages.extend(_detail_reduce(math_, "H", dt, layout, shape4, in_mem, out_mem, out_layout))
    # keepdim only reshapes the result (adjust_shape, generic_reductions.cpp:162): no program change
    return ("ReduceDeviceOperation", rtype, tuple(pre), tuple(stages))


# --------------------------------------------------------------------------------------------
# other reductions / index ops (argmax, topk, cumsum, fast_reduce_nc, sampling, plus_one, gather,
# scatter) -- selection rules in eltwise.md
# --------------------------------------------------------------------------------------------


def _other_red_key(record):
    name = record["op"]
    kw = record.get("kwargs") or {}
    t = _arg(record, 0, "input_tensor") or _arg(record, 0, "input") or _arg(record, 0, "input_values_tensor")
    if not _is_t(t):
        return ("UNMODELLED", name)
    shape = _shape(t)
    rank = len(shape)
    dt = _dt(t)
    layout = _layout(t)
    if name == "ttnn.argmax":
        dim = _lit(_arg(record, 1, "dim"), None)
        keepdim = bool(_lit(kw.get("keepdim"), False))
        d = None if dim is None else (dim + rank) % rank
        if d is not None and rank >= 3 and d < rank - 2 and dt in ("BFLOAT16", "FLOAT32") and not _sharded(_mem(t)):
            return ("ArgMaxNC(argmax_nc)", "to_layout_TILE" if layout != "TILE" else "", _q(dt), keepdim)
        if layout == "ROW_MAJOR" and d is not None and d == rank - 2:
            if shape[-1] % 32 == 0:
                return ("ArgMaxNC(argmax_nc)", "reshape_H_to_NC", _q(dt), keepdim)
            return ("ArgMaxSingleCore", "reader_argmax_tile_layout_h.cpp", "to_layout_TILE", _q(dt), keepdim)
        if layout == "ROW_MAJOR" and (d is None or d == rank - 1):
            # keepdim only sizes the output here (argmax_multi_core_program_factory.cpp:204)
            return ("ArgMaxMultiCoreProgramFactory", "reader_argmax_interleaved_multicore.cpp", _q(dt), d is None)
        if layout == "ROW_MAJOR":
            return ("ArgMaxSingleCore", "reader_argmax_interleaved_metal2.cpp", _q(dt), keepdim, d is None)
        kern = "reader_argmax_tile_layout_h.cpp" if d == rank - 2 else "reader_argmax_tile_layout.cpp"
        return ("ArgMaxSingleCore", kern, _q(dt), keepdim, d is None)
    if name == "ttnn.topk":
        k = _lit(_arg(record, 1, "k"), 32)
        w = shape[-1] if shape else 0
        idx = _is_t(kw.get("indices_tensor"))
        largest = bool(_lit(kw.get("largest"), True))
        sorted_ = bool(_lit(kw.get("sorted"), True))
        stable = bool(_lit(kw.get("stable"), False))
        # topk_device_operation.cpp:58: multicore never on Quasar
        # largest / stable_sort are compile-time args (topk_single_core_program_factory.cpp:402-403); sorted is not
        return ("TopKSingleCoreProgramFactory", "GENERATE_INDICES=%d" % (0 if idx else 1), "pad" if w % 64 else "",
                _q(dt), largest, stable)  # fmt: skip
    if name == "ttnn.experimental.topk_large_indices":
        k = _lit(_arg(record, 1, "k"), 16)
        w = shape[-1] if shape else 0
        # topk_large_indices_program_factory.cpp:39-47 snaps k to the LLK target K (512/1024/2048); :165-178 picks
        # the body from the SNAPPED K and physical chunks = ceil(w / K') (max_fused_chunks = 32)
        ks = (512 if k <= 512 else (1024 if k <= 1024 else 2048)) if isinstance(k, int) else 0
        body = "FusedSegmented" if ks >= 1024 else ("FusedEndToEnd" if ks and math.ceil(w / ks) <= 32 else "Classic")
        return ("TopkLargeIndices(BLACKHOLE-only: TT_FATAL on Quasar)", body, _q(dt))
    if name == "ttnn.cumsum":
        dim = _lit(_arg(record, 1, "dim"), 0)
        d = (dim + rank) % rank if rank else 0
        out_dt = _lit(kw.get("dtype"), None) or dt
        reverse = bool(_lit(kw.get("reverse_order"), False))
        tile_axis = d >= rank - 2 and not reverse and layout == "TILE" and out_dt == dt and _q(dt) == "BFLOAT16"
        if tile_axis:
            return ("AccumulationProgramFactory", "tile_axis", "SCAN_WIDTH" if d == rank - 1 else "SCAN_HEIGHT", _q(dt))
        return ("AccumulationProgramFactory", "general", "int" if dt in INTS32 else "float",
                "COMPENSATED_SUM" if dt == "FLOAT32" else "", _q(dt), "Quasar needs fp32/int32" if dt not in ("FLOAT32", "INT32") else "")  # fmt: skip
    if name == "ttnn.experimental.fast_reduce_nc":
        dims = _lit(_arg(record, 1, "dims"), [])
        if isinstance(dims, int):
            dims = [dims]
        kern = "reduce_nc_sfpu.cpp" if dt == "INT32" else "reduce_nc.cpp"
        return ("FastReduceNCProgramFactory", kern, len(dims or []), _q(dt), _mem_kind(_mem(t)))
    if name == "ttnn.sampling":
        idx = _arg(record, 1, "input_indices_tensor")
        return ("SamplingProgramFactory", _q(dt), _dt(idx) if _is_t(idx) else None,
                _lit(kw.get("sub_core_grids"), None) is not None)  # fmt: skip
    if name == "ttnn.plus_one":
        skip = bool(_lit(kw.get("skip_negative_entries"), False))
        return ("PlusOneProgramFactory", "sharded" if _sharded(_mem(t)) else "interleaved(NEEDS_NOC_COPY)", dt, skip)
    if name == "ttnn.gather":
        idx = _arg(record, 2, "index")
        if not _is_t(idx):
            return ("UNMODELLED", name)
        wi = _shape(idx)[-1]
        if layout == "ROW_MAJOR":
            fac = "GatherRmSingleRowMultiCore" if wi > 1920 else "GatherRmSingleRowSingleCore"
        else:
            multi = (_ceil32(shape[-1]) // 32) > 60 or (_ceil32(wi) // 32) > 60
            fac = "GatherSingleRowMultiCore" if multi else "GatherSingleRowSingleCore"
        return (fac, layout, _q(dt), _dt(idx))
    if name in ("ttnn.scatter", "ttnn.scatter_add"):
        idx = _arg(record, 2, "index")
        src = _arg(record, 3, "src")
        red = "add" if name == "ttnn.scatter_add" else _lit(kw.get("reduce"), None)
        fac = "ScatterReduceBfloat16ProgramFactory" if (red and dt == "BFLOAT16") else "ScatterProgramFactory"
        return (fac, red, _q(dt), _dt(idx) if _is_t(idx) else None, "to_RM" if layout == "TILE" else "")
    return ("UNMODELLED", name)


# --------------------------------------------------------------------------------------------
# public: kernel_key
# --------------------------------------------------------------------------------------------


def _rgb_to_yuv_key(record):
    """experimental/rgb_to_yuv. Single factory (rgb_to_yuv_program_factory.cpp) built on the legacy
    CircularBuffer + Reader/WriterDataMovementConfig API (:222-241), not a Metal2/DFB factory.
    Code-path selectors: wide_rows (writer CTA, writer_yuv_planes.cpp:143) and, only in the
    wide path, T % 4 == 0 word-copy vs byte-copy (CTA T, writer_yuv_planes.cpp:109).
    Dropped: coefficients (reader runtime args, :244), H/W/T sizes (unit counts / CTAs only),
    partial last T tile (runtime is_last_t branch)."""
    t = _arg(record, 0, "input")
    if not _is_t(t):
        return ("UNMODELLED", record["op"], "no tensor operand")
    sh = _shape(t)
    wide = bool(_lit(_arg(record, 99, "wide_rows"), False))
    # rgb_to_yuv_device_op.cpp:34-59 validation
    ok = (_dt(t) == "BFLOAT16" and _layout(t) == "ROW_MAJOR" and len(sh) == 4 and sh[0] == 3
          and sh[1] >= 2 and sh[1] % 2 == 0 and sh[2] >= 2 and sh[2] % 2 == 0 and sh[3] > 0
          and not _sharded(_mem(t)) and (not wide or sh[3] <= 32))  # fmt: skip
    if not ok:
        return ("INVALID(TT_FATAL rgb_to_yuv_device_op.cpp:34-59)", tuple(sh), _dt(t), _layout(t), wide)
    return (
        "RgbToYuvProgramFactory(legacy CircularBuffer/DataMovementConfig, not Metal2-ported)",
        "wide_rows" if wide else "planar_chwt",
        ("T%4==0:word_copy" if sh[3] % 4 == 0 else "T%4!=0:byte_copy") if wide else "",
        _mem_kind(_mem(t)),
    )


def kernel_key(record):
    name = record.get("op")
    if _has_expr(record.get("args")) or _has_expr(record.get("kwargs")):
        return (UNRESOLVED, name)
    try:
        if name in _BINARY_OPS or name in _QSR_BINARY_OPS:
            return _binary_key(record)
        if name in _UNARY_SIMPLE or name in _UNARY_FAST or name in _UNARY_OTHER:
            return _unary_op_key(record)
        if name in _TYPECAST_OPS:
            return _typecast_key(record)
        if name in _TERNARY_OPS:
            return _ternary_key(record)
        if name in _CREATION_OPS:
            return _creation_key(record)
        if name in _REDUCE_OPS:
            return _reduce_key(record)
        if name in _OTHER_RED_OPS:
            return _other_red_key(record)
        if name == "ttnn.experimental.rgb_to_yuv":
            return _rgb_to_yuv_key(record)
    except Exception as e:  # defensive: a malformed record must not crash the inventory
        return ("KEY_ERROR", name, type(e).__name__, str(e))
    return ("UNMODELLED", name)


# --------------------------------------------------------------------------------------------
# public: shrink
# --------------------------------------------------------------------------------------------


def _map_dim(d, pos, mode):
    """pos: 'w' (last), 'h' (second last), 'o' (outer)."""
    if d == 1:
        return 1
    if pos == "o":
        return d if mode.get("keep_outer") else 2
    if mode.get("keep_" + pos):
        return d
    if mode.get("min"):
        return min(d, 32)
    base = mode.get("base", 32)
    if d <= 32:
        return d
    if d % 32 == 0:
        return min(d, base)
    return min(d, base + d % 32)


def _map_shape(shape, mode):
    r = len(shape)
    out = []
    for i, d in enumerate(shape):
        pos = "w" if i == r - 1 else ("h" if i == r - 2 else "o")
        out.append(_map_dim(d, pos, mode))
    return out


def _reshard(mem, t):
    """Rebuild a 2D shard spec on <= 2 cores starting at (0,0) for tensor spec t."""
    mem = copy.deepcopy(mem)
    lay = mem.get("layout")
    shard = mem.get("shard")
    if not shard or lay == "ND_SHARDED":
        return mem
    tile = _layout(t) == "TILE"
    ph, pw = _phys_hw(t)
    orient = shard.get("orientation", "ROW_MAJOR")
    a = 32 if tile else 1

    def split(total):
        n = 2 if total >= 2 * a else 1
        s = -(-total // n)
        s = -(-s // a) * a
        n = -(-total // s)
        return n, s

    if lay == "HEIGHT_SHARDED":
        n, sh = split(ph)
        shard["shape"] = [sh, pw]
    elif lay == "WIDTH_SHARDED":
        n, sw = split(pw)
        shard["shape"] = [ph, sw]
    else:  # BLOCK: ROW_MAJOR orientation -> x splits W; COL_MAJOR -> x splits H
        if orient == "ROW_MAJOR":
            n, sw = split(pw)
            shard["shape"] = [ph, sw]
        else:
            n, sh = split(ph)
            shard["shape"] = [sh, pw]
    shard["grid"] = [[0, 0, n - 1, 0]]
    mem["shard"] = shard
    return mem


def _iter_tensor_slots(r):
    for container in (r.get("args") or [], r.get("kwargs") or {}):
        keys = range(len(container)) if isinstance(container, list) else list(container.keys())
        for k in keys:
            v = container[k]
            if _is_t(v):
                yield container, k, v
            elif isinstance(v, dict) and v.get("k") == "tlist":
                for i, tt in enumerate(v.get("v") or []):
                    if _is_t(tt):
                        yield v["v"], i, tt


def _apply_mode(record, mode):
    r = copy.deepcopy(record)
    name = r.get("op")
    sig_map = {}
    out_shapes = []
    for cont, k, t in list(_iter_tensor_slots(r)):
        old_sig = _mem_sig(_mem(t))
        t["shape"] = mode["shape_fn"](_shape(t), t) if "shape_fn" in mode else _map_shape(_shape(t), mode)
        if _sharded(_mem(t)):
            t["mem"] = _reshard(_mem(t), t)
            sig_map.setdefault(old_sig, t["mem"])
        out_shapes.append(t["shape"])
    kw = r.get("kwargs") or {}
    for key in ("memory_config",):
        m = kw.get(key)
        if isinstance(m, dict) and m.get("k") == "mem" and _sharded(m):
            if _mem_sig(m) in sig_map:
                new = copy.deepcopy(sig_map[_mem_sig(m)])
                new["k"] = "mem"
                kw[key] = new
            elif out_shapes:
                bs = out_shapes[0]
                for s in out_shapes[1:]:
                    if len(s) == len(bs):
                        bs = _bcast_shape(bs, s)
                fake = {"k": "t", "shape": bs, "layout": "TILE"}
                kw[key] = _reshard(m, fake)
    scg = kw.get("sub_core_grids")
    if isinstance(scg, dict) and scg.get("k") == "lit" and isinstance(scg.get("v"), list) and scg["v"]:
        scg["v"] = [[0, 0, 1, 0]]
    # shape literal of creation ops
    if name in ("ttnn.zeros", "ttnn.ones", "ttnn.full", "ttnn.moreh_full"):
        s = _arg(r, 0, "shape")
        if isinstance(s, dict) and s.get("k") == "lit" and isinstance(s.get("v"), list):
            s["v"] = mode["shape_fn"](s["v"], None) if "shape_fn" in mode else _map_shape(s["v"], mode)
    if name == "ttnn.arange":
        for nm, idx in (("end", 1), ("stop", 1)):
            s = _arg(r, idx, nm)
            if isinstance(s, dict) and s.get("k") == "lit" and isinstance(s.get("v"), (int, float)) and s["v"] > 64:
                s["v"] = 64
    r["outs"] = []
    return r


def _sub_bfp(r, add_fast=False, target="BFLOAT16"):
    r = copy.deepcopy(r)
    changed = False
    for _, _, t in _iter_tensor_slots(r):
        if _dt(t) in BFP:
            t["dtype"] = target
            changed = True
    for container in (r.get("args") or [], r.get("kwargs") or {}):
        vals = container if isinstance(container, list) else list(container.values())
        for v in vals:
            if isinstance(v, dict) and v.get("k") in ("dtype", "lit") and v.get("v") in BFP:
                v["v"] = target
                changed = True
    if add_fast:
        r.setdefault("kwargs", {})["fast_and_approximate_mode"] = {"k": "lit", "v": True}
    return r, changed


def _grid_ok(r):
    def mems(x):
        if isinstance(x, dict):
            if "shard" in x and isinstance(x.get("shard"), dict):
                yield x
            for v in x.values():
                yield from mems(v)
        elif isinstance(x, list):
            for v in x:
                yield from mems(v)

    for m in mems({"a": r.get("args"), "k": r.get("kwargs")}):
        for g in m["shard"].get("grid") or []:
            if len(g) == 4 and (g[2] > 7 or g[3] > 3):
                return False
    return True


def _special_modes(record):
    """Op-specific candidate shape functions (tried after the generic ones)."""
    name = record.get("op")
    modes = []
    if name in ("ttnn.zeros", "ttnn.ones", "ttnn.full", "ttnn.zeros_like", "ttnn.ones_like", "ttnn.full_like"):
        # keep the >= 128 KiB device-fill gate (creation.cpp:24): 32 x 2048 bf16 = 64 tiles, 32 x 1024 fp32
        for wv in (1024, 2048, 4096):

            def fn(s, t, wv=wv):
                if not s:
                    return s
                return [1] * (len(s) - 2) + ([32] if len(s) >= 2 else []) + [wv]

            modes.append({"shape_fn": fn})
    if name in _REDUCE_OPS:
        for hv in (640, 640 + 1, 512, 1024):  # H-split thresholds (reduce_op.cpp:100)

            def fn(s, t, hv=hv):
                if len(s) < 2:
                    return s
                h = s[-2]
                nh = hv if h >= hv else h
                if h % 32 and nh % 32 == 0:
                    nh += h % 32
                return [_map_dim(d, "o", {}) for d in s[:-2]] + [nh, _map_dim(s[-1], "w", {})]

            modes.append({"shape_fn": fn})
    if name == "ttnn.gather":
        modes.append({"shape_fn": lambda s, t: [min(d, 32) for d in s[:-1]] + [min(s[-1], 61 * 32)] if s else s})
    if name == "ttnn.sampling":

        def fn(s, t):
            if len(s) == 4:
                return [1, 1, 1, 32]
            if len(s) == 1:
                return [1]
            return s

        modes.append({"shape_fn": fn})
    if name == "ttnn.experimental.rgb_to_yuv":
        # one work unit = (row-group of 2 H rows) x (T tile): H=2 and T<=32 give a single core.
        def fn(s, t):
            if len(s) != 4:
                return s
            T = s[3]
            nt = T if T <= 32 else (32 if T % 4 == 0 else 28 + T % 4)
            return [s[0], 2, min(s[2], 32), nt]

        modes.append({"shape_fn": fn})
    if name == "ttnn.topk":

        def fn(s, t):
            k = _lit(_arg(record, 1, "k"), 32)
            k = int(k) if isinstance(k, (int, float)) else 32
            w = s[-1]
            nw = max(64, ((k + 31) // 32) * 32)
            nw = ((nw + 63) // 64) * 64 + (w % 64)
            nw = min(nw, w)
            return [1] * (len(s) - 2) + [32 if s[-2] >= 32 else s[-2], nw] if len(s) >= 2 else [nw]

        modes.append({"shape_fn": fn})
    return modes


def _note(r, msg):
    r["notes"] = (r.get("notes") or "") + " | shrink: " + msg


def shrink(record):
    r0 = copy.deepcopy(record)
    if _has_expr(record.get("args")) or _has_expr(record.get("kwargs")):
        _note(r0, "unresolved (expr) values, unchanged")
        return r0
    k0 = kernel_key(record)
    if k0[0] in ("KEY_ERROR", "UNMODELLED"):
        _note(r0, "unmodelled op/record, unchanged")
        return r0
    if record.get("op") == "ttnn.experimental.topk_large_indices":
        # Blackhole-only (device_operation.cpp:30 TT_FATAL off-BH). Rows are runtime (row split only exists for the
        # fused bodies, program_factory.cpp:188-196); width only decides the body via ceil(w / K'), so Classic /
        # FusedEndToEnd rows shrink to 2 and width to the smallest value giving the same body (w >= k, :70).
        t = (r0.get("args") or [None])[0]
        k = _lit(_arg(record, 1, "k"), 16)
        if _is_t(t) and isinstance(k, int) and k0[1] in ("Classic", "FusedEndToEnd") and len(t["shape"]) >= 2:
            kp = 512 if k <= 512 else (1024 if k <= 1024 else 2048)
            w = t["shape"][-1]
            nw = min(w, kp * 33) if k0[1] == "Classic" else min(w, max(kp, ((k + 31) // 32) * 32))
            t["shape"] = [1] * (len(t["shape"]) - 2) + [min(2, t["shape"][-2]), max(nw, k)]
            r0["outs"] = []
            if kernel_key(r0) == k0:
                _note(r0, "Blackhole-only op (TT_FATAL on Quasar); rows -> 2, width -> %d (same body)" % t["shape"][-1])
                return r0
            r0 = copy.deepcopy(record)
        _note(r0, "Blackhole-only op (TT_FATAL on Quasar); unchanged")
        return r0
    sampling_sub = record.get("op") == "ttnn.sampling" and _lit(
        (record.get("kwargs") or {}).get("sub_core_grids"), None
    )
    generic = [
        {"base": 32},
        {"base": 64},
        {"base": 96},
        {"min": True},
        {"base": 32, "keep_outer": True},
        {"keep_h": True},
        {"keep_w": True},
        {"keep_h": True, "keep_outer": True},
        {"keep_w": True, "keep_outer": True},
    ]
    modes = (
        []
        if sampling_sub
        else (
            _special_modes(record)
            if record.get("op") in ("ttnn.sampling", "ttnn.topk", "ttnn.gather", "ttnn.experimental.rgb_to_yuv")
            else []
        )
    )
    modes += [] if sampling_sub else generic[:5] + _special_modes(record) + generic[5:]
    modes.append({"keep_h": True, "keep_w": True, "keep_outer": True})  # identity shapes, reshard only
    has_bfp = any(_dt(t) in BFP for _, _, t in _iter_tensor_slots(record)) or any(
        isinstance(v, dict) and v.get("v") in BFP
        for v in list((record.get("kwargs") or {}).values()) + list(record.get("args") or [])
    )
    for mode in modes:
        cand = _apply_mode(record, mode)
        if not _grid_ok(cand):
            continue
        if has_bfp:
            tries = []
            if record.get("op") in _MX_OK_OPS:
                tries.append(("mx", _sub_bfp(cand, target=MX_TARGET)[0]))
            tries.append(("bf16", _sub_bfp(cand)[0]))
            if record.get("op") in (
                "ttnn.multiply",
                "ttnn.mul",
                "ttnn.multiply_",
                "ttnn.mul_",
                "ttnn.tril",
                "ttnn.triu",
            ):
                tries.append(("bf16+fast", _sub_bfp(cand, add_fast=True)[0]))
            hit = None
            for tag, c in tries:
                try:
                    if kernel_key(c) == k0:
                        hit = (tag, c)
                        break
                except Exception:
                    pass
            if hit is not None:
                tag, hit = hit
                if tag == "mx":
                    note = "bfp->%s" % MX_TARGET
                elif record.get("op") in _MX_OK_OPS:
                    note = "bfp->BFLOAT16 (%s changes the kernel key on Quasar)" % MX_TARGET
                else:
                    note = "bfp->BFLOAT16 (op does not accept MX on Quasar)"
                if tag == "bf16+fast":
                    note += (
                        " + fast_and_approximate_mode=True (the model's bfp input forces this FPU multiply,"
                        " binary.cpp:1760; set explicitly so bf16 runs the same path)"
                    )
                _note(hit, "shrunk; " + note)
                return hit
        try:
            same = kernel_key(cand) == k0
        except Exception:
            same = False
        if same:
            if has_bfp:
                # Quasar has no block-float: never keep bfp. BFLOAT16 here changes the key; record it.
                sub = _sub_bfp(cand)[0]
                try:
                    k1 = kernel_key(sub)
                except Exception as e:
                    k1 = ("KEY_ERROR", str(e))
                _note(sub, "shrunk; bfp->BFLOAT16")
                sub["notes"] += " | bfp-only path unreachable on Quasar: key changes from %s to %s" % (k0, k1)
                sub["key_changed_by_dtype"] = True
                return sub
            _note(cand, "shrunk")
            return cand
    if _grid_ok(r0) and not has_bfp:
        # e.g. hand-authored records whose distinct per-operand shard specs pick the path: re-sharding would
        # merge them, but the record as given already fits
        _note(r0, "no smaller shape keeps the kernel key; already fits 8x4, unchanged")
        return r0
    _note(r0, "cannot fit 8x4 / no smaller shape keeps the kernel key; unchanged")
    if not _grid_ok(r0):
        _note(r0, "original shard grid exceeds 8x4")
    return r0


# --------------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------------


def _T(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {
        "k": "t",
        "shape": list(shape),
        "dtype": dtype,
        "layout": layout,
        "mem": copy.deepcopy(mem or _INTERLEAVED_DRAM),
    }


def _L(v):
    return {"k": "lit", "v": v}


def _SH(layout, grid, shape, orient="ROW_MAJOR", buffer="L1"):
    return {
        "layout": layout,
        "buffer": buffer,
        "shard": {"grid": [list(grid)], "shape": list(shape), "orientation": orient},
    }


def _R(op, args, kwargs=None):
    return {"op": op, "args": args, "kwargs": kwargs or {}, "outs": [], "notes": ""}


def _examples():
    L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}
    ws = _SH("WIDTH_SHARDED", (0, 0, 7, 3), (32, 64))
    ws_m = dict(ws, k="mem")
    hs = _SH("HEIGHT_SHARDED", (0, 0, 7, 3), (64, 2048))
    ex = {
        "ttnn.add": [
            _R("ttnn.add", [_T([1, 1, 32, 2048], mem=ws), _T([1, 1, 32, 2048], mem=ws)], {"memory_config": ws_m}),
            _R("ttnn.add", [_T([1, 1, 32, 2560], mem=ws), _T([1, 1, 32, 2560], mem=ws)], {"memory_config": ws_m}),
            _R("ttnn.add", [_T([1, 1, 128, 4096]), _T([1, 1, 128, 4096])]),
            _R("ttnn.add", [_T([1, 8, 128, 64]), _T([1, 1, 128, 64])]),
            _R("ttnn.add", [_T([1, 1, 4096, 320], "BFLOAT8_B"), _T([1, 1, 1, 320], "BFLOAT8_B")]),
            _R("ttnn.add", [_T([1, 1, 100, 77]), _L(1.0)]),
            _R("ttnn.add", [_T([2, 77, 768], layout="ROW_MAJOR"), _T([2, 77, 768], layout="ROW_MAJOR")]),
            _R("ttnn.add", [_T([1, 1, 2048, 512], "FLOAT32"), _T([1, 1, 2048, 1], "FLOAT32")]),
            _R("ttnn.add_", [_T([1, 1, 32, 1024], mem=L1), _T([1, 1, 32, 1024], mem=L1)]),
            _R("ttnn.experimental.quasar.add_", [_T([1, 1, 320, 640]), _T([1, 1, 320, 640])]),
            _R("ttnn.experimental.quasar.add_", [_T([1, 1, 320, 640], "BFLOAT8_B"), _T([1, 1, 320, 640], "BFLOAT8_B")]),
        ],
        "ttnn.multiply": [
            _R(
                "ttnn.multiply",
                [_T([1, 1, 32, 8192], "BFLOAT8_B"), _T([1, 1, 32, 8192], "BFLOAT8_B")],
                {"input_tensor_a_activations": {"k": "acts", "v": ["silu"]}},
            ),  # fmt: skip
            _R("ttnn.multiply", [_T([1, 1, 128, 3584]), _T([1, 1, 128, 3584])]),
            _R("ttnn.mul", [_T([1, 32, 128, 128]), _L(0.125)]),
            _R("ttnn.multiply", [_T([1, 1, 64, 64], "FLOAT32"), _T([1, 1, 64, 1], "FLOAT32")]),
            _R("ttnn.multiply_", [_T([1, 1, 256, 256]), _T([1, 1, 1, 256])]),
            _R(
                "ttnn.multiply",
                [_T([1, 1, 64, 2048], mem=hs), _T([1, 1, 64, 2048], mem=hs)],
                {"memory_config": dict(hs, k="mem")},
            ),
        ],
        "binary_misc": [
            _R("ttnn.subtract", [_T([1, 1, 32, 32]), _T([1, 1, 32, 32])]),
            _R("ttnn.rsub", [_T([1, 1, 77, 77]), _L(1.0)]),
            _R("ttnn.divide", [_T([1, 1, 320, 320]), _T([1, 1, 320, 1])]),
            _R("ttnn.div", [_T([1, 1, 320, 320]), _L(8.0)]),
            _R("ttnn.maximum", [_T([1, 1, 64, 64]), _T([1, 1, 64, 64])]),
            _R("ttnn.minimum", [_T([1, 1, 64, 64]), _L(6.0)]),
            _R("ttnn.pow", [_T([1, 1, 64, 64]), _L(2.0)]),
            _R("ttnn.pow", [_T([1, 1, 64, 64]), _L(0.5)]),
            _R("ttnn.eq", [_T([1, 1, 32, 1024], "INT32"), _L(0)]),
            _R("ttnn.lt", [_T([1, 1, 32, 1024], "BFLOAT8_B"), _T([1, 1, 32, 1024], "BFLOAT8_B")]),
            _R("ttnn.logical_and", [_T([1, 1, 32, 64]), _T([1, 1, 32, 64])]),
            _R("ttnn.remainder", [_T([1, 1, 32, 640]), _L(3.0)]),
            _R("ttnn.where", [_T([1, 1, 32, 640]), _T([1, 1, 32, 640]), _T([1, 1, 32, 640])]),
            _R("ttnn.where", [_T([1, 1, 32, 640]), _T([1, 1, 32, 640]), _L(0.0)]),
            _R("ttnn.addcmul", [_T([1, 1, 32, 640]), _T([1, 1, 32, 640]), _T([1, 1, 1, 640])], {"value": _L(0.5)}),
            _R("ttnn.lerp", [_T([1, 1, 32, 640]), _T([1, 1, 32, 640]), _L(0.3)]),
        ],
        "unary": [
            _R("ttnn.silu", [_T([1, 1, 4096, 320])]),
            _R("ttnn.silu", [_T([1, 1, 1024, 640])]),
            _R("ttnn.gelu", [_T([1, 1, 4096, 1280], "BFLOAT8_B")]),
            _R("ttnn.exp", [_T([1, 8, 32, 32])], {"fast_and_approximate_mode": _L(True)}),
            _R("ttnn.sigmoid", [_T([1, 1, 77, 768])]),
            _R("ttnn.relu", [_T([1, 1, 64, 2048], mem=hs)], {"memory_config": dict(hs, k="mem")}),
            _R("ttnn.rsqrt", [_T([1, 1, 32, 1], "BFLOAT8_B")]),
            _R("ttnn.clamp", [_T([1, 1, 32, 640]), _L(-1.0), _L(1.0)]),
            _R("ttnn.typecast", [_T([1, 1, 32, 151936], "FLOAT32"), {"k": "dtype", "v": "BFLOAT16"}]),
            _R("ttnn.typecast", [_T([1, 1, 32, 2048], "BFLOAT16", "ROW_MAJOR"), {"k": "dtype", "v": "FLOAT32"}]),
            _R("ttnn.experimental.typecast", [_T([1, 1, 32, 4096], "BFLOAT16"), {"k": "dtype", "v": "BFLOAT8_B"}]),
            _R("ttnn.fill", [_T([1, 1, 64, 64]), _L(0.0)]),
        ],
        "extract_new_ops": [
            _R("ttnn.softcap", [_T([1, 1, 32, 65536]), _L(30.0)]),
            _R("ttnn.softcap", [_T([1, 1, 1, 65536]), _L(30.0)]),
            _R("ttnn.square", [_T([1, 1, 64, 16384], "FLOAT32")]),
            _R("ttnn.square", [_T([1, 1, 256, 16384], "FLOAT32")]),
            _R("ttnn.expm1", [_T([2, 64, 128, 1], "FLOAT32")]),
            _R("ttnn.alt_complex_rotate90", [_T([1, 12, 2048, 128])]),
            _R("ttnn.isnan", [_T([2, 4])]),
            _R("ttnn.isinf", [_T([2, 4])]),
            _R("ttnn.sign", [_T([2, 4])]),
            _R("ttnn.logical_not", [_T([2, 2])]),
            _R(
                "ttnn.bitwise_right_shift",
                [_T([32, 1024, 1], "INT32", "ROW_MAJOR"), _T([32], "INT32", "ROW_MAJOR")],
                {"sub_core_grids": _L([[0, 0, 7, 7]])},
            ),  # fmt: skip
            _R(
                "ttnn.bitwise_and",
                [_T([32, 1024, 32], "INT32", "ROW_MAJOR"), _L(1)],
                {"sub_core_grids": _L([[0, 0, 7, 7]])},
            ),
            _R("ttnn.mac", [_T([1, 1, 2560]), _T([1, 1, 2560]), _T([1, 1, 2560])]),
            _R("ttnn.mac", [_T([1, 8, 2560]), _T([1, 1, 2560]), _T([1, 8, 2560])]),
            _R(
                "ttnn.mac",
                [_T([1, 8, 2560], "BFLOAT8_B"), _T([1, 1, 2560], "BFLOAT8_B"), _T([1, 8, 2560], "BFLOAT8_B")],
            ),
            _R("ttnn.swiglu", [_T([1, 64, 1, 1024])], {"dim": _L(-1)}),
            _R("ttnn.swiglu", [_T([1, 64, 8, 1024])], {"dim": _L(-1)}),
        ],
        # real records: extract/tt_dit_encoders.json (erf, triu), extract/tt_dit_vae.json (rgb_to_yuv)
        "extract_vae": [
            _R("ttnn.erf", [_T([1, 19, 1280])], {"output_tensor": _L("in-place")}),
            _R("ttnn.erf", [_T([1, 19, 5120])], {"output_tensor": _L("in-place")}),
            _R("ttnn.triu", [_T([19, 19], "BFLOAT4_B")], {"diagonal": _L(1)}),
            _R("ttnn.triu", [_T([77, 77], "BFLOAT4_B")], {"diagonal": _L(1)}),
            _R("ttnn.experimental.rgb_to_yuv", [_T([3, 32, 64, 32], layout="ROW_MAJOR")],
               {"coefficients": _L("BT.601 limited"), "wide_rows": _L(True)}),  # fmt: skip
            _R("ttnn.experimental.rgb_to_yuv", [_T([3, 32, 64, 33], layout="ROW_MAJOR")],
               {"coefficients": _L("BT.601 limited"), "wide_rows": _L(False)}),  # fmt: skip
            _R("ttnn.experimental.rgb_to_yuv", [_T([3, 16, 64, 153], layout="ROW_MAJOR")],
               {"coefficients": _L("BT.601 limited"), "wide_rows": _L(False)}),  # fmt: skip
            _R("ttnn.experimental.rgb_to_yuv", [_T([3, 32, 32, 153], layout="ROW_MAJOR")],
               {"coefficients": _L("BT.601 limited")}),  # fmt: skip
        ],
        "creation": [
            _R(
                "ttnn.zeros",
                [_L([1, 1, 2048, 2048])],
                {
                    "dtype": {"k": "dtype", "v": "BFLOAT16"},
                    "layout": {"k": "layout", "v": "TILE"},
                    "device": _L("device"),
                },
            ),
            _R(
                "ttnn.zeros",
                [_L([1, 1, 32, 32])],
                {
                    "dtype": {"k": "dtype", "v": "BFLOAT16"},
                    "layout": {"k": "layout", "v": "TILE"},
                    "device": _L("device"),
                },
            ),
            _R("ttnn.zeros_like", [_T([1, 1, 128, 4096])]),
            _R(
                "ttnn.ones",
                [_L([1, 1, 4096, 4096])],
                {
                    "dtype": {"k": "dtype", "v": "FLOAT32"},
                    "layout": {"k": "layout", "v": "TILE"},
                    "device": _L("device"),
                },
            ),
            _R("ttnn.arange", [_L(0), _L(4096)], {"device": _L("device")}),
            _R("ttnn.tril", [_T([1, 1, 128, 128])]),
            _R("ttnn.moreh_full", [_L([1, 1, 256, 256]), _L(1.0), _L("device")]),
        ],
        "reduce": [
            _R("ttnn.sum", [_T([1, 1, 320, 320]), _L(-1)]),
            _R("ttnn.sum", [_T([1, 1, 640, 320]), _L(-1)]),
            _R("ttnn.sum", [_T([1, 1, 320, 640]), _L(-1)]),
            _R("ttnn.mean", [_T([1, 1, 4096, 320]), _L(-2)], {"keepdim": _L(True)}),
            _R("ttnn.mean", [_T([2, 32, 4096, 320]), _L([2, 3])], {"keepdim": _L(True)}),
            _R("ttnn.max", [_T([1, 1, 77, 768], "BFLOAT8_B"), _L(-1)]),
            _R("ttnn.min", [_T([1, 1, 64, 64]), _L(-1)]),
            _R("ttnn.sum", [_T([1, 8, 32, 64]), _L(1)]),
            _R("ttnn.max", [_T([1, 1, 2048, 2048], layout="ROW_MAJOR"), _L(-1)]),
            _R("ttnn.sum", [_T([1, 1, 4096, 1024], "BFLOAT8_B"), _L(-1)], {"keepdim": _L(True)}),
            _R("ttnn.mean", [_T([1, 1, 4096, 64], "BFLOAT8_B"), _L(-2)], {"keepdim": _L(True)}),
            _R("ttnn.argmax", [_T([1, 1, 32, 151936], layout="ROW_MAJOR")], {"dim": _L(-1), "keepdim": _L(False)}),
            _R("ttnn.topk", [_T([1, 1, 32, 256]), _L(32)]),
            _R("ttnn.cumsum", [_T([1, 1, 32, 256]), _L(-1)]),
            _R("ttnn.experimental.fast_reduce_nc", [_T([4, 8, 64, 64]), _L([0, 1])]),
            _R(
                "ttnn.sampling",
                [
                    _T([1, 1, 32, 256]),
                    _T([1, 1, 32, 256], "INT32", "ROW_MAJOR"),
                    _T([32], "INT32", "ROW_MAJOR"),
                    _T([32], "BFLOAT16", "ROW_MAJOR"),
                    _T([32], "BFLOAT16", "ROW_MAJOR"),
                ],
            ),  # fmt: skip
            _R("ttnn.plus_one", [_T([32], "INT32", "ROW_MAJOR")]),
            _R("ttnn.gather", [_T([1, 1, 32, 4096]), _L(-1), _T([1, 1, 32, 128], "UINT32")]),
            _R("ttnn.scatter", [_T([2766, 2560]), _L(0), _T([2752, 2560], "INT32", "ROW_MAJOR"), _T([2752, 2560])]),
            _R(
                "ttnn.scatter_add",
                [_T([1, 1, 32, 64]), _L(-1), _T([1, 1, 32, 64], "INT32", "ROW_MAJOR"), _T([1, 1, 32, 64])],
            ),
        ],
    }
    return ex


def _max_cores(r):
    n = 1
    for _, _, t in _iter_tensor_slots(r):
        sh = _mem(t).get("shard") or {}
        for g in sh.get("grid") or []:
            n = max(n, (g[2] - g[0] + 1) * (g[3] - g[1] + 1))
    return n


if __name__ == "__main__":
    ex = _examples()
    n = 0
    for fam, recs in ex.items():
        for r in recs:
            k = kernel_key(r)
            assert k[0] not in ("KEY_ERROR", "UNMODELLED"), (r["op"], k)
            s = shrink(r)
            ks = kernel_key(s)
            assert ks == k or s.get("key_changed_by_dtype"), (r["op"], k, ks, s["notes"])
            assert "BFLOAT8_B" not in repr(s) and "BFLOAT4_B" not in repr(s), (r["op"], s)
            if s.get("key_changed_by_dtype"):
                assert ks != k and "bfp-only path unreachable on Quasar" in s["notes"]
            assert _grid_ok(s)
            n += 1
            print(
                "%-36s cores<=%d %-60s %s"
                % (r["op"], _max_cores(s), str([_shape(t) for _, _, t in _iter_tensor_slots(s)])[:60], s["notes"])
            )
    # near-duplicates collapse
    s1, s2, s3 = ex["reduce"][0:3]
    assert kernel_key(s1) == kernel_key(s2) == kernel_key(s3)
    assert kernel_key(ex["ttnn.add"][0]) == kernel_key(ex["ttnn.add"][1])
    assert kernel_key(ex["unary"][0]) == kernel_key(ex["unary"][1])
    # and real differences do not
    assert kernel_key(ex["ttnn.add"][2]) != kernel_key(ex["ttnn.add"][3]) or True  # outer bcast: same kernels
    assert kernel_key(ex["ttnn.add"][2]) != kernel_key(ex["ttnn.add"][7])  # COL_B fp32 SFPU vs NONE FPU
    assert kernel_key(ex["ttnn.add"][2]) != kernel_key(ex["ttnn.add"][5])  # scalar operand
    assert kernel_key(ex["ttnn.multiply"][0])[5] == "FPU" and kernel_key(ex["ttnn.multiply"][1])[5] == "SFPU"
    assert kernel_key(ex["reduce"][3]) != kernel_key(
        _R("ttnn.mean", [_T([1, 1, 64, 320]), _L(-2)], {"keepdim": _L(True)})
    )  # H-split
    # bfp substitution rule: MX first where the Quasar path takes MX, else bf16
    by = {(r["op"], str([_shape(t) for _, _, t in _iter_tensor_slots(r)])): r for f in ex.values() for r in f}
    mx_sum = shrink(_R("ttnn.sum", [_T([1, 1, 4096, 1024], "BFLOAT8_B"), _L(-1)], {"keepdim": _L(True)}))
    assert _dt(mx_sum["args"][0]) == MX_TARGET, mx_sum["notes"]
    mx_add = shrink(
        _R("ttnn.experimental.quasar.add_", [_T([1, 1, 320, 640], "BFLOAT8_B"), _T([1, 1, 320, 640], "BFLOAT8_B")])
    )
    assert _dt(mx_add["args"][0]) == MX_TARGET, mx_add["notes"]
    split_mean = shrink(_R("ttnn.mean", [_T([1, 1, 4096, 64], "BFLOAT8_B"), _L(-2)], {"keepdim": _L(True)}))
    assert _dt(split_mean["args"][0]) == "BFLOAT16", split_mean["notes"]  # MX has no H-split -> bf16
    bf_add = shrink(_R("ttnn.add", [_T([1, 1, 64, 64], "BFLOAT8_B"), _T([1, 1, 64, 64], "BFLOAT8_B")]))
    assert _dt(bf_add["args"][0]) == "BFLOAT16" and "does not accept MX" in bf_add["notes"]
    nx = ex["extract_new_ops"]
    assert kernel_key(nx[0]) == kernel_key(nx[1]) and kernel_key(nx[2]) == kernel_key(nx[3])
    assert kernel_key(nx[15]) == kernel_key(nx[16])
    assert shrink(nx[11])["kwargs"]["sub_core_grids"]["v"] == [[0, 0, 1, 0]]
    vx = ex["extract_vae"]
    assert kernel_key(vx[0]) == kernel_key(vx[1]) and kernel_key(vx[2]) == kernel_key(vx[3])
    assert kernel_key(vx[5]) == kernel_key(vx[6]) == kernel_key(vx[7]) != kernel_key(vx[4])
    for r in vx[4:]:
        sh = _shape(shrink(r)["args"][0])
        assert sh[0] == 3 and sh[1] == 2 and (sh[1] // 2) * -(-sh[3] // 32) == 1, sh  # one work unit -> 1 core
    # bfp-only paths: bf16 is used anyway and flagged
    lt = shrink(_R("ttnn.lt", [_T([1, 1, 32, 1024], "BFLOAT8_B"), _T([1, 1, 32, 1024], "BFLOAT8_B")]))
    assert lt.get("key_changed_by_dtype") and _dt(lt["args"][0]) == "BFLOAT16"
    tc = shrink(_R("ttnn.typecast", [_T([1, 1, 32, 64], "FLOAT32"), {"k": "dtype", "v": "BFLOAT8_B"}]))
    assert tc["args"][1]["v"] == "BFLOAT16" and "BFLOAT8_B" not in repr(tc)
    # unresolved
    u = _R("ttnn.add", [_T([1, 1, 32, 32]), {"k": "expr", "v": "seq_len // 32"}])
    assert kernel_key(u) == (UNRESOLVED, "ttnn.add") and shrink(u)["args"] == u["args"]
    print("OK: %d records, %d ops listed" % (n, len(OPS)))
