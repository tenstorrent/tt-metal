# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Python port of tt-metal's fused-activation (unary SFPU) define generator.

Ported from ``ttnn/cpp/ttnn/operations/eltwise/unary/common/unary_op_utils.cpp`` and ``unary_op_utils.hpp``
at tt-metal commit ``30e9bf9a1ee61a8bb8337ba7404b0993985b411c`` (``PORTED_FROM_COMMIT``):

* ``sfpu_defines`` is ``ttnn::operations::unary::utils::get_defines<float>(op_type, params, id, idst, dtype)``,
  i.e. ``get_defines_impl`` -> ``get_op_init_and_func`` (``get_op_init_and_func_parameterized<float>`` when
  ``params`` is non-empty, else ``get_op_init_and_func_default``) -> ``update_macro_defines`` /
  ``get_macro_definition``. Stock minimal_matmul calls it as
  ``get_defines(act.op_type, act.params, "ACTIVATION", "fused_act_dst_id", output_dtype)`` and its compute kernel
  runs ``SFPU_OP_INIT_ACTIVATION`` once and ``SFPU_OP_FUNC_ACTIVATION`` per DEST tile index.
* Also ported: ``is_parametrized_type``, the int32/uint32 compare-scalar helpers, ``scalar_fits_integer_dtype``
  (binary_op_utils.cpp), ``datatype_to_dataformat_converter`` (tt_metal/impl/tensor/tensor_types.cpp) and the
  ``tt::DataFormat`` values (tt_backend_api_types.hpp) that TYPECAST emits.

Strings are reproduced byte for byte: ``{:#x}`` is Python ``'{:#x}'``; ``std::bit_cast<uint32_t>(float)`` is
``struct.unpack('<I', struct.pack('<f', x))``; every param is rounded to float32 first (the C++ params are
``float``); ``1.0f / p`` is float32 division; a float formatted with ``{}`` (POWER_ITERATIVE, SQRT, messages) uses
fmt's shortest round-trip form (``_fmt_float``). ``(int32_t)f`` truncates toward zero. Out-of-range float->int
casts are UB in C++; the port reproduces what the x86-64 build does (cvttss2si): ``(int32_t)`` of NaN or an
out-of-range value is INT32_MIN, ``(uint32_t)`` keeps the low 32 bits of the int64 truncation (so -1.0 -> 0xffffffff;
NaN and |x| >= 2^63 -> 0).

Where the C++ throws (TT_FATAL / TT_THROW / default case) the port raises ``NotImplementedError`` (the op type has
no emitter for this dtype or this params-or-not path) or ``ValueError`` (bad, missing or extra params; missing
dtype), with the C++ message. Release builds compile TT_ASSERT out, so the C++ reads ``params[1]`` out of bounds
when an op that needs two params gets one (undefined behaviour); the port raises ``ValueError`` instead.

Re-checking after a rebase (host only, no device):
  1. ``git -C <tt-metal> diff 30e9bf9a1ee6 -- ttnn/cpp/ttnn/operations/eltwise/unary/common/
     ttnn/cpp/ttnn/operations/eltwise/binary/common/binary_op_utils.cpp tt_metal/impl/tensor/tensor_types.cpp
     tt_metal/api/tt-metalium/tt_backend_api_types.hpp`` and port any change to the functions above.
  2. ``python check_unary_sfpu.py`` (next to this file, in every op that carries it) -- checks the op-type lists, the
     include macros and every emitted string against the C++ text; add ``--oracle`` to also compile a tiny C++
     driver that calls the real ``get_defines<float>`` in ``build/lib/_ttnncpp.so`` and diff it case by case.
"""

import math
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import ttnn

PORTED_FROM_COMMIT = "30e9bf9a1ee61a8bb8337ba7404b0993985b411c"

# ---------------------------------------------------------------------------------------------------------------
# Tables (op types are keyed by their enum *name*, so a renamed/removed enum member never breaks the import)
# ---------------------------------------------------------------------------------------------------------------

# enum class UnaryOpType (unary_op_types.hpp), in declaration order (= enum value).
CPP_UNARY_OP_TYPES: Tuple[str, ...] = (
    "EXP", "RECIP", "GELU", "GELU_TANH", "RELU", "SQRT", "SIGMOID", "LOG", "LOG1P", "TANH", "LOG2", "LOG10",
    "SIN", "COS", "COSH", "SINH", "ABS", "ABS_INT32", "SIGN", "SQUARE", "EQZ", "NEZ", "GTZ", "LTZ", "GEZ", "LEZ",
    "RELU_MAX", "RELU_MIN", "POWER", "POWER_ITERATIVE", "LEAKY_RELU", "ELU", "EXP2", "HEAVISIDE", "EXPM1",
    "SIGNBIT", "ASIN", "ACOS", "ACOSH", "RSQRT", "RELU6", "ATAN", "ASINH", "ATANH", "ERF", "ERFC", "ISINF",
    "ISPOSINF", "ISNEGINF", "ISNAN", "LOGICAL_NOT_UNARY", "ISFINITE", "ERFINV", "I0", "I1", "TAN", "RSUB",
    "RDIV", "SILU", "SOFTPLUS", "IDENTITY", "NEG", "ADD_UNARY_SFPU", "SUB_UNARY_SFPU", "MUL_UNARY_SFPU",
    "DIV_UNARY_SFPU", "UNARY_NE", "UNARY_EQ", "UNARY_GT", "UNARY_LT", "UNARY_GE", "UNARY_LE", "TILED_PROD",
    "TYPECAST", "BITCAST", "BITWISE_XOR", "BITWISE_NOT", "BITWISE_AND", "BITWISE_OR", "RIGHT_SHIFT", "FLOOR",
    "CEIL", "TRUNC", "FRAC", "ROUND", "LEFT_SHIFT", "REMAINDER", "FMOD", "DROPOUT", "FILL", "PRELU_SFPU",
    "ZERO_POINT", "ALT_COMPLEX_ROTATE90", "MISH", "HARDMISH", "MAXIMUM", "MINIMUM", "TANHSHRINK", "THRESHOLD",
    "SOFTSHRINK", "HARDSHRINK", "HARDTANH", "HARDSIGMOID", "HARDSWISH", "WHERE_TSS", "MAC_TSS", "SOFTSIGN",
    "CELU", "CLAMP_TSS", "SELU", "RPOW", "CBRT", "LOGSIGMOID", "LOGIT", "XIELU", "LGAMMA", "DIGAMMA",
    "POLYGAMMA", "SOFTCAP",
)  # fmt: skip

# is_parametrized_type (unary_op_utils.hpp).
PARAMETRIZED_TYPES = frozenset(
    (
        "RELU_MAX", "RELU_MIN", "POWER", "POWER_ITERATIVE", "LEAKY_RELU", "ELU", "GELU", "GELU_TANH", "RSQRT",
        "SQRT", "HEAVISIDE", "ERF", "RSUB", "RDIV", "EXP", "SOFTPLUS", "XIELU", "ADD_UNARY_SFPU", "SUB_UNARY_SFPU",
        "MUL_UNARY_SFPU", "DIV_UNARY_SFPU", "UNARY_NE", "UNARY_EQ", "UNARY_GT", "UNARY_LT", "UNARY_GE",
        "UNARY_LE", "TYPECAST", "BITCAST", "BITWISE_XOR", "BITWISE_AND", "BITWISE_OR", "RIGHT_SHIFT",
        "LEFT_SHIFT", "REMAINDER", "FILL", "ROUND", "SIGMOID", "LOGIT", "PRELU_SFPU", "FMOD", "MINIMUM",
        "MAXIMUM", "LOG", "LOG10", "LOG2", "LOG1P", "TANH", "SOFTSHRINK", "HARDSHRINK", "WHERE_TSS", "MAC_TSS",
        "CELU", "SOFTCAP", "HARDTANH", "THRESHOLD", "CLAMP_TSS", "SELU", "RPOW", "MISH", "POLYGAMMA",
    )
)  # fmt: skip

# get_macro_definition (unary_op_utils.cpp); every other op type -> _DEFAULT_MACRO.
_DEFAULT_MACRO = "SFPU_OP_COMPUTE_KERNEL_API_INCLUDE"
MACRO_DEFINITIONS: Dict[str, str] = {
    "EXP": "SFPU_OP_EXP_INCLUDE",
    **dict.fromkeys(("GELU", "GELU_TANH"), "SFPU_OP_GELU_INCLUDE"),
    "RECIP": "SFPU_OP_RECIP_INCLUDE",
    "SQRT": "SFPU_OP_SQRT_INCLUDE",
    "RSQRT": "SFPU_OP_RSQRT_INCLUDE",
    "CBRT": "SFPU_OP_CBRT_INCLUDE",
    "ERFINV": "SFPU_OP_ERFINV_INCLUDE",
    **dict.fromkeys(("ERFC", "ERF"), "SFPU_OP_ERF_ERFC_INCLUDE"),
    "ELU": "SFPU_OP_ELU_INCLUDE",
    **dict.fromkeys(("RELU", "RELU6", "RELU_MAX", "RELU_MIN", "LEAKY_RELU"), "SFPU_OP_RELU_FAMILY_INCLUDE"),
    **dict.fromkeys(
        ("ADD_UNARY_SFPU", "SUB_UNARY_SFPU", "MUL_UNARY_SFPU", "DIV_UNARY_SFPU"), "SFPU_OP_BINOP_WITH_SCALAR_INCLUDE"
    ),
    **dict.fromkeys(("FLOOR", "CEIL", "TRUNC", "FRAC", "ROUND"), "SFPU_OP_ROUND_FAMILY_INCLUDE"),
    "RSUB": "SFPU_OP_RSUB_INCLUDE",
    **dict.fromkeys(("ISINF", "ISNAN", "ISNEGINF", "ISPOSINF", "ISFINITE"), "SFPU_OP_ISINF_ISNAN_INCLUDE"),
    "LOGICAL_NOT_UNARY": "SFPU_OP_LOGICAL_NOT_INCLUDE",
    "I0": "SFPU_OP_I0_INCLUDE",
    "I1": "SFPU_OP_I1_INCLUDE",
    **dict.fromkeys(
        ("ACOS", "ACOSH", "ASIN", "ASINH", "ATAN", "ATANH", "COS", "COSH", "SIN", "SINH", "TAN"),
        "SFPU_OP_TRIG_FAMILY_INCLUDE",
    ),
    "NEG": "SFPU_OP_NEG_INCLUDE",
    "SOFTPLUS": "SFPU_OP_SOFTPLUS_INCLUDE",
    "XIELU": "SFPU_OP_XIELU_INCLUDE",
    "LOGSIGMOID": "SFPU_OP_LOGSIGMOID_INCLUDE",
    "SELU": "SFPU_OP_SELU_INCLUDE",
    "PRELU_SFPU": "SFPU_OP_PRELU_INCLUDE",
    "TYPECAST": "SFPU_OP_TYPECAST_INCLUDE",
    **dict.fromkeys(("BITWISE_AND", "BITWISE_OR", "BITWISE_XOR"), "SFPU_OP_BITWISE_INCLUDE"),
    "BITWISE_NOT": "SFPU_OP_BITWISE_NOT_INCLUDE",
    **dict.fromkeys(("LEFT_SHIFT", "RIGHT_SHIFT"), "SFPU_OP_SHIFT_INCLUDE"),
    "REMAINDER": "SFPU_OP_REMAINDER_INCLUDE",
    "FMOD": "SFPU_OP_FMOD_INCLUDE",
    "FILL": "SFPU_OP_FILL_INCLUDE",
    "LOG1P": "SFPU_OP_LOG1P_INCLUDE",
    **dict.fromkeys(
        ("UNARY_NE", "UNARY_EQ", "UNARY_GT", "UNARY_LT", "UNARY_GE", "UNARY_LE")
        + ("GTZ", "LTZ", "EQZ", "LEZ", "GEZ", "NEZ"),
        "SFPU_OP_UNARY_COMP_INCLUDE",
    ),
    "WHERE_TSS": "SFPU_OP_WHERE_INCLUDE",
    "MAC_TSS": "SFPU_OP_MAC_INCLUDE",
    "CLAMP_TSS": "SFPU_OP_CLAMP_INCLUDE",
    **dict.fromkeys(("SOFTSHRINK", "HARDSHRINK", "SOFTSIGN", "HARDSIGMOID", "CELU"), "SFPU_OP_ACTIVATIONS_INCLUDE"),
    "THRESHOLD": "SFPU_OP_THRESHOLD_INCLUDE",
    "HARDTANH": "SFPU_OP_HARDTANH_INCLUDE",
    "RPOW": "SFPU_OP_RPOW_INCLUDE",
    "HARDMISH": "SFPU_OP_HARDMISH_INCLUDE",
    "SOFTCAP": "SFPU_OP_SOFTCAP_INCLUDE",
    "LGAMMA": "SFPU_OP_LGAMMA_INCLUDE",
    "DIGAMMA": "SFPU_OP_DIGAMMA_INCLUDE",
    "TANHSHRINK": "SFPU_OP_TANHSHRINK_INCLUDE",
    "POLYGAMMA": "SFPU_OP_POLYGAMMA_INCLUDE",
    "MISH": "SFPU_OP_MISH_INCLUDE",
}

# get_op_init_and_func_default: dtype-independent cases, (init, func with "{}" = idst).
_DEFAULT_FIXED: Dict[str, Tuple[str, str]] = {
    "BITWISE_NOT": ("bitwise_not_tile_init();", "bitwise_not_tile({});"),
    "RECIP": ("recip_tile_init();", "recip_tile({});"),
    "GELU": ("gelu_tile_init();", "gelu_tile({});"),
    "GELU_TANH": ("gelu_tanh_tile_init();", "gelu_tanh_tile({});"),
    "LOG": ("log_tile_init();", "log_tile({});"),
    "LOG1P": ("log1p_tile_init();", "log1p_tile({});"),
    "TANH": ("tanh_tile_init();", "tanh_tile({});"),
    "SIN": ("sin_tile_init();", "sin_tile({});"),
    "COS": ("cos_tile_init();", "cos_tile({});"),
    "COSH": ("cosh_tile_init();", "cosh_tile({});"),
    "SINH": ("sinh_tile_init();", "sinh_tile({});"),
    "ISFINITE": ("isfinite_tile_init();", "isfinite_tile({});"),
    "ISINF": ("isinf_tile_init();", "isinf_tile({});"),
    "ISPOSINF": ("isposinf_tile_init();", "isposinf_tile({});"),
    "ISNEGINF": ("isneginf_tile_init();", "isneginf_tile({});"),
    "ISNAN": ("isnan_tile_init();", "isnan_tile({});"),
    "I0": ("i0_tile_init();", "i0_tile({});"),
    "I1": ("i1_tile_init();", "i1_tile({});"),
    "EXP": ("exp_tile_init();", "exp_tile({});"),
    "SIGMOID": ("sigmoid_tile_init();", "sigmoid_tile({});"),
    "ERF": ("erf_tile_init();", "erf_tile({});"),
    "ERFC": ("erfc_tile_init();", "erfc_tile({});"),
    "ERFINV": ("erfinv_tile_init();", "erfinv_tile({});"),
    "LOG10": ("log_with_base_tile_init();", "log_with_base_tile({}, 0x3ede5bd9u);"),
    "LOG2": ("log_with_base_tile_init();", "log_with_base_tile<false, true>({}, 0x3fb8aa3bu);"),
    "ABS_INT32": ("abs_tile_init();", "abs_tile_int32({});"),
    "SIGN": ("sign_tile_init();", "sign_tile({});"),
    "TILED_PROD": ("tiled_prod_tile_init();", "tiled_prod_tile({});"),
    "SQRT": ("sqrt_tile_init();", "sqrt_tile({});"),
    "RSQRT": ("rsqrt_tile_init();", "rsqrt_tile({});"),
    "CBRT": ("cbrt_tile_init();", "cbrt_tile({});"),
    "EXP2": ("exp2_tile_init();", "exp2_tile({});"),
    "EXPM1": ("expm1_tile_init();", "expm1_tile({});"),
    "ASIN": ("asin_tile_init();", "asin_tile({});"),
    "ASINH": ("asinh_tile_init();", "asinh_tile({});"),
    "ACOS": ("acos_tile_init();", "acos_tile({});"),
    "ACOSH": ("acosh_tile_init();", "acosh_tile({});"),
    "ATAN": ("atan_tile_init();", "atan_tile({});"),
    "ATANH": ("atanh_tile_init();", "atanh_tile({});"),
    "TAN": ("tan_tile_init();", "tan_tile({});"),
    "SILU": ("silu_tile_init();", "silu_tile({});"),
    "ALT_COMPLEX_ROTATE90": ("alt_complex_rotate90_tile_init();", "alt_complex_rotate90_tile({});"),
    "HARDSIGMOID": ("hardsigmoid_tile_init();", "hardsigmoid_tile({});"),
    "SOFTSIGN": ("softsign_tile_init();", "softsign_tile({});"),
    "HARDMISH": ("hardmish_tile_init();", "hardmish_tile({});"),
    "DIGAMMA": ("digamma_tile_init();", "digamma_tile({});"),
    "TANHSHRINK": ("tanhshrink_tile_init();", "tanhshrink_tile({});"),
}
# get_op_init_and_func_default cases that return {} (an empty init and func: the tile is just copied).
_DEFAULT_EMPTY = frozenset(("LGAMMA", "IDENTITY", "BITCAST", "HARDSWISH", "LOGSIGMOID"))
# get_op_init_and_func_default cases whose text depends on the dtype (handled in _init_and_func_default).
_DEFAULT_BY_DTYPE = frozenset(
    ("RELU", "SIGNBIT", "LOGICAL_NOT_UNARY", "ABS", "SQUARE", "EQZ", "NEZ", "LTZ", "GTZ", "GEZ", "LEZ")
    + ("FLOOR", "CEIL", "TRUNC", "FRAC", "RELU6", "NEG")
)
# Every case label of get_op_init_and_func_default.
DEFAULT_TYPES = frozenset(_DEFAULT_FIXED) | _DEFAULT_EMPTY | _DEFAULT_BY_DTYPE
# Every case label of get_op_init_and_func_parameterized (ERFC has a case there but is not parametrized, so the
# TT_FATAL(is_parametrized_type) at the top rejects it first).
PARAMETERIZED_SWITCH_TYPES = PARAMETRIZED_TYPES | frozenset(("ERFC",))

# tt::tt_metal::datatype_to_dataformat_converter, by DataType name -> tt::DataFormat value.
_DATAFORMAT_OF_DATATYPE: Dict[str, int] = {
    "BFLOAT16": 5,  # Float16_b
    "BFLOAT8_B": 6,  # Bfp8_b
    "BFLOAT4_B": 7,  # Bfp4_b
    "FLOAT32": 0,  # Float32
    "INT32": 8,  # Int32
    "INT8": 14,  # Int8
    "UINT32": 24,  # UInt32
    "UINT16": 9,  # UInt16
    "UINT8": 30,  # UInt8
    "FP8_E4M3": 26,  # Fp8_e4m3
    "MXFP8_E4M3": 20,  # MxFp8P
    "MXFP8_E5M2": 18,  # MxFp8R
    "MXFP6_E2M3": 21,  # MxFp6P
    "MXFP6_E3M2": 19,  # MxFp6R
    "MXFP4": 22,  # MxFp4
    "MXINT8": 12,  # MxInt8
    "MXINT4": 16,  # MxInt4
    "MXINT2": 17,  # MxInt2
}
# enum class tt::tt_metal::DataType values (tensor_types.hpp), used for the C++ cast (DataType)params[i].
CPP_DATATYPE_VALUES: Dict[str, int] = {
    "BFLOAT16": 0, "FLOAT32": 1, "UINT32": 2, "BFLOAT8_B": 3, "BFLOAT4_B": 4, "UINT8": 5, "UINT16": 6,
    "INT32": 7, "FP8_E4M3": 8, "INT8": 9, "MXFP8_E4M3": 10, "MXFP8_E5M2": 11, "MXFP6_E2M3": 12,
    "MXFP6_E3M2": 13, "MXFP4": 14, "MXINT8": 15, "MXINT4": 16, "MXINT2": 17, "INVALID": 18,
}  # fmt: skip
_DATATYPE_NAME_OF_VALUE = {v: k for k, v in CPP_DATATYPE_VALUES.items()}

_MISSING_DTYPE = "Missing input dtype: Expected a valid input dtype, but none was provided."
_U32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------------------------------------------
# C++ scalar semantics
# ---------------------------------------------------------------------------------------------------------------


def _f32(x: float) -> float:
    """static_cast<float>(double): round to the nearest float32 (overflow -> +-inf, like IEEE)."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _bits(x: float) -> int:
    """std::bit_cast<uint32_t>(float) of a float32 value."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _recip(x: float) -> float:
    """1.0f / x in float32 (double division then rounding to float32 is exact here: 53 >= 2*24 + 2)."""
    if x == 0.0:
        return math.copysign(math.inf, x)
    return _f32(1.0 / x)


def _f2i32(x: float) -> int:
    """(int32_t)float: truncation toward zero; NaN / out of range -> INT32_MIN (x86 cvttss2si)."""
    if x != x or not (-2147483648.0 <= x < 2147483648.0):
        return -2147483648
    return int(x)


def _f2u32(x: float) -> int:
    """(uint32_t)float: truncation toward zero; out of range keeps the low 32 bits of the x86-64 int64 truncation
    (cvttss2si r64), so negative values wrap and NaN / |x| >= 2^63 give 0."""
    if x != x or not (-9223372036854775808.0 <= x < 9223372036854775808.0):
        return 0
    return int(x) & _U32


def _shortest_f32(x: float) -> Tuple[int, int]:
    """Shortest round-trip decimal of a positive finite float32 (Dragonbox, as fmt uses it): the smallest number of
    significant digits that reads back as x, the candidate closest to x among those, ties to even.
    Returns (digits, exp10) with x ~= digits * 10**exp10."""
    bits = _bits(x)
    biased, frac = bits >> 23, bits & 0x7FFFFF
    m, e = (frac, -149) if biased == 0 else (frac | 0x800000, biased - 150)
    # Round-to-nearest-even interval around x = m * 2^e, in units of 2^(e-2); closed iff m is even. The gap below a
    # power of two is half the gap above it.
    mid = 4 * m
    lo = mid - (1 if (frac == 0 and biased > 1) else 2)
    hi = mid + 2
    closed = m % 2 == 0
    e2 = e - 2
    k = int(math.floor(math.log10(x))) + 2  # above any candidate; walk down to the first level that has one
    while True:
        num = (1 << e2 if e2 > 0 else 1) * (10**-k if k < 0 else 1)  # X * 2^e2 / 10^k == X * num / den
        den = (1 << -e2 if e2 < 0 else 1) * (10**k if k > 0 else 1)
        lo_n, hi_n = lo * num, hi * num
        if closed:
            d_lo, d_hi = -((-lo_n) // den), hi_n // den
        else:
            d_lo, d_hi = lo_n // den + 1, (hi_n - 1) // den
        if d_lo <= d_hi:
            q, r = divmod(mid * num, den)
            if 2 * r > den or (2 * r == den and q % 2 == 1):
                q += 1
            return min(max(q, d_lo), d_hi), k
        k -= 1


def _fmt_float(x: float) -> str:
    """fmt::format("{}", (float)x): shortest round-trip digits, fixed notation when the decimal exponent is in
    [-4, 7) (exp_upper<float>() == 7), else d[.ddd]e+XX; "nan", "inf", "-0" as fmt prints them."""
    x = _f32(x)
    negative = math.copysign(1.0, x) < 0
    sign = "-" if negative else ""
    if x != x:
        return sign + "nan"
    if math.isinf(x):
        return sign + "inf"
    if x == 0.0:
        return sign + "0"
    digits, exp10 = _shortest_f32(abs(x))
    s = str(digits)
    n = len(s)
    out_exp = exp10 + n - 1
    if out_exp < -4 or out_exp >= 7:
        mantissa = s[0] + ("." + s[1:] if n > 1 else "")
        return f"{sign}{mantissa}e{'-' if out_exp < 0 else '+'}{abs(out_exp):02d}"
    if exp10 >= 0:
        return sign + s + "0" * exp10
    point = n + exp10
    if point > 0:
        return sign + s[:point] + "." + s[point:]
    return sign + "0." + "0" * (-point) + s


def _op_str(name: str) -> str:
    """fmt::format("{}", UnaryOpType::X)."""
    return f"UnaryOpType::{name}"


def _bitwise_shift_data_format_str(name: str, dt: Optional[str]) -> str:
    if dt is None:
        raise ValueError(
            f"Missing input dtype for op_type {_op_str(name)}: a valid integer input dtype (Int32/UInt32/UInt16) "
            "is required."
        )
    if dt == "INT32":
        return "Int32"
    if dt == "UINT32":
        return "UInt32"
    if dt == "UINT16":
        return "UInt16"
    raise NotImplementedError(
        f"Unsupported input dtype for bitwise/shift op_type {_op_str(name)}: expected Int32, UInt32, or UInt16."
    )


def _int32_compare_scalar_word(scalar: float, name: str) -> int:
    """int32_compare_scalar_word<float> (scalar_fits_int32 -> binary::utils::scalar_fits_integer_dtype)."""
    fits = math.isfinite(scalar) and math.trunc(scalar) == scalar and -2147483648.0 <= scalar < 2147483648.0
    if not fits:
        raise ValueError(
            f"Unary: {_op_str(name)} on DataType::INT32 data cannot represent the scalar {_fmt_float(scalar)}: it "
            "must be a finite integer within the range of DataType::INT32. Use an integral scalar in that range, "
            "or run the compare on floating-point data."
        )
    return _f2i32(scalar) & _U32


def _uint32_comparison_scalar(name: str, param: float) -> int:
    """uint32_comparison_scalar<float>."""
    if not (param >= 0.0 and param < 4294967296.0 and math.trunc(param) == param):
        raise ValueError(
            f"{_op_str(name)} on a UInt32 tensor requires an integral scalar in [0, 2^32), got {_fmt_float(param)}"
        )
    return _f2u32(param)


def _dataformat_of(param: float) -> int:
    """static_cast<uint32_t>(datatype_to_dataformat_converter((DataType)param))."""
    dt = _DATATYPE_NAME_OF_VALUE.get(_f2i32(param))
    if dt not in _DATAFORMAT_OF_DATATYPE:
        raise ValueError("Unsupported DataType")
    return _DATAFORMAT_OF_DATATYPE[dt]


def _second_param(params: Sequence[float], name: str, cpp_assert: Optional[str] = None) -> float:
    """params[1] of an op that needs two. Release C++ (TT_ASSERT compiled out, or no check at all) reads it out of
    bounds when only one is given -- undefined behaviour the port refuses."""
    if len(params) < 2:
        raise ValueError(
            cpp_assert or f"{_op_str(name)} needs 2 parameters, got {len(params)} (the C++ reads params[1] unchecked)"
        )
    return params[1]


# ---------------------------------------------------------------------------------------------------------------
# get_op_init_and_func_parameterized<float> / get_op_init_and_func_default
# ---------------------------------------------------------------------------------------------------------------


def _init_and_func_parameterized(name: str, params: Sequence[float], idst: str, dt: Optional[str]) -> Tuple[str, str]:
    if name not in PARAMETRIZED_TYPES:
        # The op takes no parameter (ValueError) or has no emitter at all (NotImplementedError).
        err = ValueError if name in DEFAULT_TYPES else NotImplementedError
        raise err(f"operator should support at least one parameter but op_type {_op_str(name)} does not")
    p0 = params[0]  # param0_raw == param0: T is float
    b0 = _bits(p0)

    if name == "FILL":
        if dt in ("INT32", "UINT32", "UINT16"):
            if dt == "UINT16":
                as_int = _f2i32(p0)
                if not (0 <= as_int <= 0xFFFF):
                    raise ValueError(f"FILL value {as_int} out of range for UInt16")
                fill_val = as_int
            elif dt == "INT32":
                fill_val = _f2i32(p0) & _U32
            else:
                fill_val = _f2u32(p0)
            data_format = {"INT32": "Int32", "UINT32": "UInt32"}.get(dt, "UInt16")
            return "fill_tile_init();", f"fill_tile_int<DataFormat::{data_format}>({idst}, {fill_val:#x}u);"
        return "fill_tile_init();", f"fill_tile_bitcast({idst}, {b0:#x}u);"
    if name == "ROUND":
        return "rounding_op_tile_init();", f"round_tile({idst}, {_f2i32(p0)});"
    if name in ("RELU_MAX", "RELU_MIN"):
        fn = "relu_max" if name == "RELU_MAX" else "relu_min"
        limit = "upper_limit" if name == "RELU_MAX" else "lower_limit"
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        init = f"{fn}_tile_init();"
        if dt == "UINT16":
            as_int = _f2i32(p0)
            if not (0 <= as_int <= 0xFFFF):
                raise ValueError(f"{name} {limit} {as_int} out of range for UInt16")
            return init, f"{fn}_tile_uint16({idst}, {_f2u32(p0)}u);"
        if dt in ("UINT32", "UINT8"):
            if dt == "UINT8":
                as_int = _f2i32(p0)
                if not (0 <= as_int <= 0xFF):
                    raise ValueError(f"{name} {limit} {as_int} out of range for UInt8")
            return init, f"{fn}_tile_uint32({idst}, {_f2u32(p0)}u);"
        if dt == "INT32":
            return init, f"{fn}_tile_int32({idst}, {_f2i32(p0) & _U32}u);"
        return init, f"{fn}_tile({idst}, {b0:#x}u);"
    if name == "POWER":
        return "power_tile_init();", f"power_tile({idst}, {b0:#x}u);"
    if name == "POWER_ITERATIVE":
        if not (p0 >= 0.0 and (math.isinf(p0) or p0 == math.floor(p0))):
            raise ValueError(f"POWER_ITERATIVE requires non-negative integer exponent, got {_fmt_float(p0)}")
        return "power_iterative_tile_init();", f"power_iterative_tile({idst}, {_fmt_float(p0)});"
    if name == "LEAKY_RELU":
        if dt in ("UINT32", "UINT16", "UINT8"):
            return "", ""
        return "leaky_relu_tile_init();", f"leaky_relu_tile({idst}, {b0:#x}u);"
    if name == "ELU":
        return "elu_tile_init();", f"elu_tile({idst}, {b0:#x}u);"
    if name == "GELU":
        u = _f2u32(p0)
        return f"gelu_tile_init<{u}u>();", f"gelu_tile<{u}u>({idst});"
    if name == "GELU_TANH":
        u = 1 if p0 != 0.0 else 0
        return f"gelu_tanh_tile_init<{u}u>();", f"gelu_tanh_tile<DST_ACCUM_MODE, {u}u>({idst});"
    if name == "LOG":
        u = _f2u32(p0)
        return f"log_tile_init<{u}u>();", f"log_tile<{u}u>({idst});"
    if name == "LOG10":
        u = _f2u32(p0)
        return f"log_with_base_tile_init<{u}u>();", f"log_with_base_tile<{u}u>({idst}, 0x3ede5bd9u);"
    if name == "LOG2":
        u = _f2u32(p0)
        return f"log_with_base_tile_init<{u}u>();", f"log_with_base_tile<{u}u, true>({idst}, 0x3fb8aa3bu);"
    if name == "LOG1P":
        u = _f2u32(p0)
        return f"log1p_tile_init<{u}u>();", f"log1p_tile<{u}u>({idst});"
    if name == "TANH":
        u = _f2u32(p0)
        return f"tanh_tile_init<{u}u>();", f"tanh_tile<{u}u>({idst});"
    if name == "HEAVISIDE":
        return "heaviside_tile_init();", f"heaviside_tile({idst}, {b0:#x}u);"
    if name in ("BITWISE_XOR", "BITWISE_AND", "BITWISE_OR", "RIGHT_SHIFT", "LEFT_SHIFT"):
        fn = name.lower()
        data_format = _bitwise_shift_data_format_str(name, dt)
        return f"{fn}_tile_init();", f"{fn}_tile<DataFormat::{data_format}>({idst}, {_f2u32(p0)}u);"
    if name == "REMAINDER":
        if dt == "UINT32":  # the float instantiation always fails here
            raise NotImplementedError("Expected integer scalar divisor (uint32 or int32)")
        return f"remainder_tile_init({b0:#x}u, {_bits(_recip(p0)):#x}u);", f"remainder_tile({idst});"
    if name == "FMOD":
        return f"fmod_tile_init({b0:#x}u, {_bits(_recip(p0)):#x}u);", f"fmod_tile({idst});"
    if name == "EXP":
        u = _f2u32(p0)
        return f"exp_tile_init<{u}u>();", f"exp_tile<{u}u>({idst});"
    if name == "SIGMOID":
        param1 = _f2u32(_second_param(params, name))
        vec_mode = _f2i32(p0)
        if vec_mode not in (2, 4):  # VecMode::C, VecMode::RC
            raise ValueError("Invalid Vector mode value. Expected vector mode C (2) or RC (4) for sigmoid")
        vec_mode_sym = "VectorMode::C" if vec_mode == 2 else "VectorMode::RC"
        return f"sigmoid_tile_init<{param1}u>();", f"sigmoid_tile<{vec_mode_sym}, {param1}u>({idst});"
    if name == "ERF":
        u = _f2u32(p0)
        return f"erf_tile_init<{u}u>();", f"erf_tile<{u}u>({idst});"
    if name == "ERFC":  # unreachable: ERFC is not parametrized (kept to mirror the switch)
        return "erfc_tile_init();", f"erfc_tile({idst});"
    if name == "RDIV":
        if len(params) != 2:
            raise ValueError("Expected rdiv to take 2 parameters (divisor, rounding mode)")
        rounding_mode = params[1]
        if not (rounding_mode == 0.0 or rounding_mode == 1.0 or rounding_mode == 2.0):
            raise ValueError(f"Invalid rdiv rounding mode {_fmt_float(rounding_mode)} (expected 0, 1 or 2)")
        mode = ("ckernel::RoundingMode::None", "ckernel::RoundingMode::Trunc", "ckernel::RoundingMode::Floor")[
            int(rounding_mode)
        ]
        return "rdiv_tile_init();", f"rdiv_tile<{mode}>({idst}, {b0:#x}u);"
    if name == "RSUB":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt in ("UINT16", "UINT8"):
            raise NotImplementedError("Unsupported data type")
        if dt in ("INT32", "UINT32"):
            return "rsub_unary_int32_tile_init();", f"rsub_unary_int32_tile({idst}, {_f2i32(p0) & _U32}u);"
        return "rsub_tile_init();", f"rsub_tile({idst}, {b0:#x}u);"
    if name == "RPOW":
        return "rpow_tile_init();", f"rpow_tile({idst}, {b0:#x}u);"
    if name in ("SUB_UNARY_SFPU", "ADD_UNARY_SFPU"):
        fn = "sub_unary" if name == "SUB_UNARY_SFPU" else "add_unary"
        if name == "ADD_UNARY_SFPU" and dt is None:  # only ADD checks for a dtype
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return "binop_with_scalar_tile_init();", f"{fn}_tile_int32({idst}, {_f2i32(p0) & _U32}u);"
        if dt == "UINT32":
            return "binop_with_scalar_tile_init();", f"{fn}_tile_int32({idst}, {_f2u32(p0)}u);"
        return "binop_with_scalar_tile_init();", f"{fn}_tile({idst}, {b0:#x}u);"
    if name == "MUL_UNARY_SFPU":
        return "binop_with_scalar_tile_init();", f"mul_unary_tile({idst}, {b0:#x}u);"
    if name == "DIV_UNARY_SFPU":
        return "binop_with_scalar_tile_init();", f"div_unary_tile({idst}, {_bits(_recip(p0)):#x}u);"
    if name in ("UNARY_NE", "UNARY_EQ", "UNARY_GT", "UNARY_LT", "UNARY_GE", "UNARY_LE"):
        cmp = name[len("UNARY_") :].lower()
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        init = f"unary_{cmp}_tile_init();"
        if dt == "INT32":
            suffix = "u" if cmp in ("ne", "eq") else ""  # the C++ omits the 'u' for gt/lt/ge/le
            return init, f"unary_{cmp}_tile_int32({idst}, {_int32_compare_scalar_word(p0, name)}{suffix});"
        if dt == "UINT32":
            return init, f"unary_{cmp}_tile_uint32({idst}, {_uint32_comparison_scalar(name, p0)}u);"
        return init, f"unary_{cmp}_tile({idst}, {b0:#x}u);"
    if name == "SOFTPLUS":
        p1 = _second_param(params, name, "Expected softplus to take 2 parameters")
        return (
            "softplus_tile_init();",
            f"softplus_tile({idst}, {b0:#x}u, {_bits(_recip(p0)):#x}u, {_bits(p1):#x}u);",
        )
    if name == "XIELU":
        p1 = _second_param(params, name, "Expected xielu to take 2 parameters (alpha_p, alpha_n)")
        return "xielu_tile_init();", f"xielu_tile({idst}, {b0:#x}u, {_bits(p1):#x}u);"
    if name == "PRELU_SFPU":
        return "prelu_tile_init();", f"prelu_tile({idst}, {b0:#x}u);"
    if name == "TYPECAST":
        p1 = _second_param(params, name, "Expected eltwise_typecast to take 2 parameters")
        df0, df1 = _dataformat_of(p0), _dataformat_of(p1)
        return f"typecast_tile_init<{df0}u, {df1}u>();", f"typecast_tile<{df0}u, {df1}u>({idst});"
    if name in ("BITCAST", "LOGIT"):  # identity kernel / its own kernel: no LLK call
        return "", ""
    if name in ("MAXIMUM", "MINIMUM"):
        fn = "unary_max" if name == "MAXIMUM" else "unary_min"
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return f"{fn}_int32_tile_init();", f"{fn}_int32_tile({idst}, {_f2i32(p0) & _U32}u);"
        if dt == "UINT32":
            return f"{fn}_uint32_tile_init();", f"{fn}_uint32_tile({idst}, {_f2u32(p0)}u);"
        return f"{fn}_tile_init();", f"{fn}_tile({idst}, {b0:#x}u);"
    if name == "CELU":
        return "celu_tile_init();", f"celu_tile({idst}, {b0:#x}u, {_bits(_recip(p0)):#x}u);"
    if name == "SOFTCAP":
        if p0 == 0.0:
            raise ValueError("SOFTCAP requires a non-zero beta")
        return "softcap_tile_init();", f"softcap_tile({idst}, {b0:#x}u, {_bits(_recip(p0)):#x}u);"
    if name == "POLYGAMMA":
        p1 = _second_param(params, name, "Expected polygamma to take 2 parameters (n, scale)")
        return "polygamma_tile_init();", f"polygamma_tile({idst}, {b0:#x}u, {_bits(p1):#x}u);"
    if name == "HARDSHRINK":
        lambda_bits = b0
        if dt == "BFLOAT16":  # pre-round lambda to bf16 (RNE), uint32 arithmetic
            bf16 = ((lambda_bits + 0x7FFF + ((lambda_bits >> 16) & 1)) & _U32) >> 16
            lambda_bits = (bf16 << 16) & _U32
        return "hardshrink_tile_init();", f"hardshrink_tile({idst}, {lambda_bits}u);"
    if name == "SOFTSHRINK":
        return "softshrink_tile_init();", f"softshrink_tile({idst}, {b0}u);"
    if name == "WHERE_TSS":
        data_format = {"INT32": "Int32", "UINT32": "UInt32", "FLOAT32": "Float32"}.get(dt, "Float16_b")
        return "where_tile_init();", f"where_tile<DataFormat::{data_format}>({idst}, 1, 2, {idst});"
    if name == "MAC_TSS":
        data_format = "Float32" if dt == "FLOAT32" else "Float16_b"
        return (
            f"mac_tile_init<DataFormat::{data_format}>();",
            f"mac_tile<DataFormat::{data_format}>({idst}, 1, 2, {idst});",
        )
    if name == "CLAMP_TSS":
        p1 = _second_param(params, name)
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return "clamp_tile_init();", f"clamp_tile_int32({idst}, {_f2i32(p0) & _U32}, {_f2i32(p1) & _U32});"
        return "clamp_tile_init();", f"clamp_tile({idst}, {b0}, {_bits(p1)});"
    if name in ("HARDTANH", "THRESHOLD"):
        fn = name.lower()
        p1 = _second_param(params, name)
        return f"{fn}_tile_init();", f"{fn}_tile({idst}, {b0:#x}u, {_bits(p1):#x}u);"
    if name == "SELU":
        if len(params) != 2:
            raise ValueError("Expected selu to take 2 parameters")
        return "selu_tile_init();", f"selu_tile({idst}, {b0:#x}u, {_bits(params[1]):#x}u);"
    if name == "MISH":
        u = _f2u32(p0)
        return f"mish_tile_init<{u}u>();", f"mish_tile<{u}u>({idst});"
    if name == "RSQRT":
        return "rsqrt_tile_init();", f"rsqrt_tile<RsqrtMode::{'Fast' if p0 != 0.0 else 'Default'}>({idst});"
    if name == "SQRT":
        return "sqrt_tile_init();", f"sqrt_tile<{_fmt_float(p0)}>({idst});"
    raise NotImplementedError(f"unexpected parameterized op type {_op_str(name)}")


def _init_and_func_default(name: str, idst: str, dt: Optional[str]) -> Tuple[str, str]:
    if name in _DEFAULT_FIXED:
        init, func = _DEFAULT_FIXED[name]
        return init, func.format(idst)
    if name in _DEFAULT_EMPTY:
        return "", ""
    if name == "RELU":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt in ("UINT32", "UINT16", "UINT8"):
            return "", ""
        if dt == "INT32":
            return "relu_tile_init();", f"relu_tile_int32({idst});"
        return "relu_tile_init();", f"relu_tile({idst});"
    if name == "SIGNBIT":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return "signbit_tile_int32_init();", f"signbit_tile_int32({idst});"
        return "signbit_tile_init();", f"        signbit_tile({idst});"
    if name == "LOGICAL_NOT_UNARY":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        data_format = {
            "INT32": "Int32",
            "UINT32": "UInt32",
            "UINT16": "UInt16",
            "FLOAT32": "Float32",
            "BFLOAT16": "Float16_b",
            "BFLOAT8_B": "Bfp8_b",
            "BFLOAT4_B": "Bfp4_b",
        }.get(dt)
        if data_format is None:  # operator<<(DataType) prints INVALID as "Invalid"
            shown = "Invalid" if dt == "INVALID" else f"DataType::{dt}"
            raise NotImplementedError(f"Unsupported data format for logical not unary: {shown}")
        return "logical_not_tile_init();", f"logical_not_tile<DataFormat::{data_format}>({idst});"
    if name == "ABS":
        if dt in ("UINT32", "UINT16", "UINT8"):
            return "", ""
        return "abs_tile_init();", f"abs_tile({idst});"
    if name == "SQUARE":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        int_format = {"INT32": "Int32", "UINT32": "UInt32", "UINT16": "UInt16"}.get(dt)
        if int_format is not None:
            return (
                f"mul_int_tile_init<DataFormat::{int_format}>();",
                f"mul_int_tile<DataFormat::{int_format}>({idst}, {idst}, {idst});",
            )
        return "square_tile_init();", f"square_tile({idst});"
    if name in ("EQZ", "NEZ"):
        fn = name.lower()
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        suffix = {"INT32": "_int32", "UINT16": "_uint16", "UINT32": "_uint32"}.get(dt, "")
        return f"{fn}_tile_init();", f"{fn}_tile{suffix}({idst});"
    if name in ("LTZ", "GTZ", "GEZ", "LEZ"):
        fn = name.lower()
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return f"{fn}_tile_init();", f"{fn}_tile_int32({idst});"
        return f"{fn}_tile_init();", f"        {fn}_tile({idst});"
    if name in ("FLOOR", "CEIL", "TRUNC", "FRAC"):
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        return "rounding_op_tile_init();", f"{name.lower()}_tile({idst});"
    if name == "RELU6":
        if dt == "UINT16":
            return "relu_max_tile_init();", f"relu_max_tile_uint16({idst}, 6u);"
        if dt in ("UINT32", "UINT8"):
            return "relu_max_tile_init();", f"relu_max_tile_uint32({idst}, 6u);"
        if dt == "INT32":
            return "relu_max_tile_init();", f"relu_max_tile_int32({idst}, 6u);"
        return "relu_max_tile_init();", f"relu_max_tile({idst}, 0x40c00000u);"
    if name == "NEG":
        if dt is None:
            raise ValueError(_MISSING_DTYPE)
        if dt == "INT32":
            return "negative_tile_init();", f"negative_tile_int32({idst});"
        return "negative_tile_init();", f"        negative_tile({idst});"
    # The op needs parameters (ValueError) or has no emitter at all (NotImplementedError).
    err = ValueError if name in PARAMETRIZED_TYPES else NotImplementedError
    raise err(f"Undefined non-parametrized op type {_op_str(name)}")


# ---------------------------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------------------------


def _string_to_unary_with_param():
    return ttnn._ttnn.activation.string_to_unary_with_param


def normalize_activation(act) -> Optional[Tuple["ttnn.UnaryOpType", Tuple[float, ...]]]:
    """(op_type, params) of a fused activation, accepting exactly what the stock ops accept; None for None.

    * str: resolved by ttnn's own ``string_to_unary_with_param`` binding (what ``ttnn.linear``/``ttnn.matmul`` do
      with ``activation="gelu"``), so the accepted names are exactly stock's.
    * ``ttnn.UnaryWithParam``: taken as is.
    * anything else (``ttnn.UnaryOpType``, ``(op_type, float|int|bool)`` tuples/lists, ...): converted by calling
      ``ttnn.UnaryWithParam(act)``, the same single-argument constructor nanobind's implicit conversion to
      ``UnaryWithParam`` calls, so it accepts what stock ``fused_activation=`` accepts -- including nanobind's
      quirks (an int that is a valid enum value is taken as that UnaryOpType) -- and rejects the rest (e.g. a
      3-tuple ``(op, p0, p1)``: build ``ttnn.UnaryWithParam(op, p0, p1)`` instead).
    Raises ValueError for anything stock would reject. Params come back as float32 values (Python floats).
    """
    if act is None:
        return None
    if isinstance(act, str):
        try:
            uwp = _string_to_unary_with_param()(act)
        except RuntimeError:
            raise ValueError(f"Unknown unary op: {act}") from None
    elif isinstance(act, ttnn.UnaryWithParam):
        uwp = act
    else:
        try:
            uwp = ttnn.UnaryWithParam(act)
        except TypeError:
            raise ValueError(
                f"not a fused activation: {act!r} (expected None, a name such as 'gelu', a ttnn.UnaryWithParam, a "
                "ttnn.UnaryOpType, or an (op_type, param) pair)"
            ) from None
    return uwp.op_type, tuple(float(p) for p in uwp.params)


def _op_name(op_type) -> str:
    if not isinstance(op_type, ttnn.UnaryOpType):
        raise TypeError(f"op_type must be a ttnn.UnaryOpType, got {op_type!r}")
    return op_type.name


def _dtype_name(dtype) -> Optional[str]:
    if dtype is None:
        return None
    if not isinstance(dtype, ttnn.DataType):
        raise TypeError(f"dtype must be a ttnn.DataType or None, got {dtype!r}")
    return dtype.name


def sfpu_defines(
    op_type: "ttnn.UnaryOpType",
    params: Optional[Iterable[float]],
    dtype: Optional["ttnn.DataType"],
    idst: str = "gen_act_dst",
    id: str = "ACTIVATION",  # noqa: A002 -- mirrors the C++ parameter name
) -> Dict[str, str]:
    """Port of ``get_defines<float>(op_type, params, id, idst, dtype)``: ``{"SFPU_OP_INIT_<id>": init,
    "SFPU_OP_FUNC_<id>": func, <include macro>: "1"}`` (keys sorted, like the std::map). ``params`` empty or None
    selects the no-parameter emitter. ``dtype`` is the dtype the emitter dispatches on (stock minimal_matmul passes
    the output dtype); None mirrors ``std::nullopt``. ``idst`` is the DEST-index expression the func is applied to.

    An init/func of "" (both empty) means the op is a plain copy for this dtype (e.g. RELU on unsigned data, or
    IDENTITY); the kernel's ``#ifdef SFPU_OP_INIT_<id>`` still fires but expands to nothing.
    Raises NotImplementedError / ValueError where the C++ throws (see the module docstring).
    """
    name = _op_name(op_type)
    dt = _dtype_name(dtype)
    try:
        ps = tuple(_f32(float(p)) for p in (params or ()))
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{_op_str(name)}: params must be numbers, got {params!r}") from e
    idst = str(idst)
    if ps:
        init, func = _init_and_func_parameterized(name, ps, idst, dt)
    else:
        init, func = _init_and_func_default(name, idst, dt)
    defines = {f"SFPU_OP_INIT_{id}": init, f"SFPU_OP_FUNC_{id}": func}
    defines[MACRO_DEFINITIONS.get(name, _DEFAULT_MACRO)] = "1"
    return dict(sorted(defines.items()))


# Sample params per op type (by name), for host checks and device sweeps. Ops that string_to_unary_with_param can
# produce use its params (the form activation="<name>" yields); the rest use the stock op's usual default. Op types
# not listed use () (the no-parameter emitter). Caveats for a device sweep:
#   WHERE_TSS / MAC_TSS read DEST tiles 1 and 2 as their extra operands (fixed indices, not idst-relative);
#   TYPECAST changes the DEST data format; BITWISE_NOT / ABS_INT32 are integer ops emitted even for float dtypes;
#   SOFTCAP's kernel exists only for Blackhole; RDIV gets only SFPU_OP_COMPUTE_KERNEL_API_INCLUDE, which does not
#   declare rdiv_tile (same in stock).
_SAMPLE_PARAMS_BY_NAME: Dict[str, Tuple[float, ...]] = {
    "GELU": (0.0,),  # "gelu" (accurate erf form); (1.0,) is "gelu_approx"
    "SIGMOID": (4.0, 0.0),  # "sigmoid": VecMode::RC, accurate
    "SQRT": (0.0,),  # "sqrt"
    "RSQRT": (0.0,),  # "rsqrt": RsqrtMode::Default
    "EXP": (1.0,),  # "exp": fast_and_approximate
    "LOG": (1.0,),  # "log"
    "LOG1P": (1.0,),  # "log1p"
    "LOG2": (1.0,),  # "log2"
    "LOG10": (1.0,),  # "log10"
    "TANH": (0.0,),  # "tanh": accurate
    "MISH": (0.0,),  # "mish"
    "HARDTANH": (-1.0, 1.0),  # "hardtanh": min, max
    "SOFTPLUS": (1.0, 20.0),  # "softplus": beta, threshold
    "XIELU": (0.8, 0.8),  # "xielu": alpha_p, alpha_n
    "SELU": (1.05070102214813232421875, 1.67326319217681884765625),  # "selu": scale, alpha
    "RELU_MAX": (6.0,),  # upper limit
    "RELU_MIN": (0.0,),  # lower limit
    "POWER": (2.0,),  # exponent
    "POWER_ITERATIVE": (2.0,),  # non-negative integer exponent
    "LEAKY_RELU": (0.01,),  # negative slope (torch default)
    "ELU": (1.0,),  # alpha
    "CELU": (1.0,),  # alpha
    "HEAVISIDE": (0.0,),  # value at x == 0
    "RSUB": (1.0,),  # 1 - x
    "RDIV": (1.0, 0.0),  # 1 / x, rounding mode None
    "ADD_UNARY_SFPU": (1.0,),
    "SUB_UNARY_SFPU": (1.0,),
    "MUL_UNARY_SFPU": (2.0,),
    "DIV_UNARY_SFPU": (2.0,),
    "UNARY_NE": (0.0,),
    "UNARY_EQ": (0.0,),
    "UNARY_GT": (0.0,),
    "UNARY_LT": (0.0,),
    "UNARY_GE": (0.0,),
    "UNARY_LE": (0.0,),
    "TYPECAST": (0.0, 1.0),  # DataType::BFLOAT16 -> DataType::FLOAT32
    "BITCAST": (0.0, 0.0),  # input dtype, output dtype (emits nothing)
    "BITWISE_XOR": (1.0,),  # integer dtypes only
    "BITWISE_AND": (1.0,),  # integer dtypes only
    "BITWISE_OR": (1.0,),  # integer dtypes only
    "RIGHT_SHIFT": (1.0,),  # integer dtypes only
    "LEFT_SHIFT": (1.0,),  # integer dtypes only
    "REMAINDER": (2.0,),  # divisor
    "FMOD": (2.0,),  # divisor
    "FILL": (1.0,),  # fill value
    "ROUND": (0.0,),  # decimals
    "PRELU_SFPU": (0.25,),  # slope (torch PReLU init)
    "MAXIMUM": (0.0,),
    "MINIMUM": (0.0,),
    "THRESHOLD": (0.5, -1.0),  # threshold, value
    "SOFTSHRINK": (0.5,),  # lambda (torch default)
    "HARDSHRINK": (0.5,),  # lambda (torch default)
    "WHERE_TSS": (1.0, 0.0),  # true value, false value
    "MAC_TSS": (1.0, 0.0),
    "CLAMP_TSS": (-1.0, 1.0),  # min, max
    "RPOW": (2.0,),  # base
    "LOGIT": (-1.0,),  # eps (emits nothing: logit has its own kernel)
    "POLYGAMMA": (1.0, 1.0),  # n, scale = (-1)^(n+1) n!
    "SOFTCAP": (50.0,),  # cap
}
SAMPLE_PARAMS: Dict["ttnn.UnaryOpType", Tuple[float, ...]] = {
    op: _SAMPLE_PARAMS_BY_NAME.get(op.name, ()) for op in ttnn.UnaryOpType
}


def float_activation_types(dtype=None) -> List["ttnn.UnaryOpType"]:
    """Op types whose ``sfpu_defines(op, SAMPLE_PARAMS[op], dtype)`` succeeds with a non-empty init/func for a float
    dtype (default bfloat16), in enum order. See the caveats above ``_SAMPLE_PARAMS_BY_NAME`` before sweeping."""
    dtype = ttnn.bfloat16 if dtype is None else dtype
    out = []
    for op in ttnn.UnaryOpType:
        try:
            defines = sfpu_defines(op, SAMPLE_PARAMS[op], dtype)
        except (NotImplementedError, ValueError):
            continue
        if defines["SFPU_OP_FUNC_ACTIVATION"]:
            out.append(op)
    return out
