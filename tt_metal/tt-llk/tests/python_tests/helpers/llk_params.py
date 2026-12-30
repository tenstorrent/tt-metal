# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from collections import namedtuple
from enum import Enum, IntEnum, IntFlag, auto

import torch

from .format_config import DataFormat

format_dict = {
    DataFormat.Tf32: torch.float32,
    DataFormat.Float32: torch.float32,
    DataFormat.Float16: torch.float16,
    DataFormat.Float16_b: torch.bfloat16,
    DataFormat.Bfp8_b: torch.bfloat16,  # BFP8 not native to PyTorch, is represented as bfloat16
    DataFormat.Bfp4_b: torch.bfloat16,  # BFP4 not native to PyTorch, is represented as bfloat16
    DataFormat.Bfp2_b: torch.bfloat16,  # BFP2 not native to PyTorch, is represented as bfloat16
    DataFormat.Int32: torch.int32,
    DataFormat.UInt32: torch.int64,
    DataFormat.Int16: torch.int16,
    DataFormat.UInt16: torch.int32,
    DataFormat.Int8: torch.int8,
    DataFormat.UInt8: torch.uint8,
    DataFormat.Int4: torch.int8,
    DataFormat.UInt4: torch.uint8,
    DataFormat.MxFp8R: torch.bfloat16,
    DataFormat.MxFp8P: torch.bfloat16,
    DataFormat.MxFp4: torch.bfloat16,
    DataFormat.MxInt8: torch.bfloat16,
    DataFormat.MxInt4: torch.bfloat16,
    DataFormat.MxInt2: torch.bfloat16,
    DataFormat.Fp8_e4m3: torch.bfloat16,
}


class MathOpType(Enum):
    """Enum for different types of math operations."""

    SFPU_UNARY = auto()
    SFPU_BINARY = auto()
    SFPU_BINARY_INT = auto()
    SFPU_TERNARY = auto()
    SFPU_BINOP_SCALAR = auto()

    FPU_BINARY = auto()
    REDUCE = auto()


# Operation specification
OpSpec = namedtuple("OpSpec", ["cpp_enum_value", "operation_type"])


class MathOperation(Enum):
    """
    An enumeration class that holds all the math operations supported by the LLKs.
    Each enum value is an OpSpec tuple containing (cpp_enum_value, operation_type).

    Operations are organized by type:
    - FPU_BINARY: Floating Point Unit binary operations
    - SFPU_UNARY: Special Function Processing Unit unary operations
    - SFPU_BINARY: Special Function Processing Unit binary operations
    - REDUCE: Reduction operations
    """

    # =============================================================================
    # FPU BINARY OPERATIONS
    # =============================================================================
    Elwadd = OpSpec("ELWADD", MathOpType.FPU_BINARY)
    Elwmul = OpSpec("ELWMUL", MathOpType.FPU_BINARY)
    Elwsub = OpSpec("ELWSUB", MathOpType.FPU_BINARY)

    # =============================================================================
    # SFPU UNARY OPERATIONS
    # =============================================================================
    Abs = OpSpec("abs", MathOpType.SFPU_UNARY)
    Atanh = OpSpec("atanh", MathOpType.SFPU_UNARY)
    Asinh = OpSpec("asinh", MathOpType.SFPU_UNARY)
    Acosh = OpSpec("acosh", MathOpType.SFPU_UNARY)
    Celu = OpSpec("celu", MathOpType.SFPU_UNARY)
    Cos = OpSpec("cosine", MathOpType.SFPU_UNARY)
    # Whole-tile column-wise cumulative sum; not element-wise, so its golden works on the
    # tilized tensor rather than per datum.
    Cumsum = OpSpec("cumsum", MathOpType.SFPU_UNARY)
    # Whole-tile column-wise cumulative product, the cumsum tile walk over a multiply chain.
    Cumprod = OpSpec("cumprod", MathOpType.SFPU_UNARY)
    Dropout = OpSpec("dropout", MathOpType.SFPU_UNARY)
    Elu = OpSpec("elu", MathOpType.SFPU_UNARY)
    # Whole-tile column-wise EMA; its golden works on the tilized tensor.
    Ema = OpSpec("ema", MathOpType.SFPU_UNARY)
    Exp = OpSpec("exponential", MathOpType.SFPU_UNARY)
    Exp2 = OpSpec("exp2", MathOpType.SFPU_UNARY)
    # b^x via the SCALE_EN path of calculate_exponential; dispatched with a bf16
    # scale of 0.5 so the op computes exp(0.5*x).
    ExpWithBase = OpSpec("exp_with_base", MathOpType.SFPU_UNARY)
    Fill = OpSpec("fill", MathOpType.SFPU_UNARY)
    # fill_rows_tile over a fixed row range (FILL_ROWS_FUSER_RANGE / FILL_ROWS_CT_FUSER_RANGE in
    # golden_generators.py); the run-time and the compile-time form.
    FillRows = OpSpec("fill_rows", MathOpType.SFPU_UNARY)
    FillRowsCt = OpSpec("fill_rows_ct", MathOpType.SFPU_UNARY)
    Gelu = OpSpec("gelu", MathOpType.SFPU_UNARY)
    # LUT approximation of gelu (the APPROXIMATION_MODE branch of calculate_gelu).
    GeluAppx = OpSpec("gelu_appx", MathOpType.SFPU_UNARY)
    GeluTanh = OpSpec("gelu_tanh", MathOpType.SFPU_UNARY)
    GeluDerivative = OpSpec("gelu_derivative", MathOpType.SFPU_UNARY)
    Hardsigmoid = OpSpec("hardsigmoid", MathOpType.SFPU_UNARY)
    Log = OpSpec("log", MathOpType.SFPU_UNARY)
    # log_base(x); dispatched with base_scale = fp16a(1/ln 2) -> log2(x).
    LogWithBase = OpSpec("log_with_base", MathOpType.SFPU_UNARY)
    # log_with_base with the log10 scale; Quasar only.
    Log10 = OpSpec("log10", MathOpType.SFPU_UNARY)
    Log1p = OpSpec("log1p", MathOpType.SFPU_UNARY)
    Neg = OpSpec("negative", MathOpType.SFPU_UNARY)
    Reciprocal = OpSpec("reciprocal", MathOpType.SFPU_UNARY)
    Relu = OpSpec("relu", MathOpType.SFPU_UNARY)
    ReshuffleRows = OpSpec("reshuffle_rows", MathOpType.SFPU_UNARY)
    Rsqrt = OpSpec("rsqrt", MathOpType.SFPU_UNARY)
    # add_rsqrt_tile: rsqrt(x + addend), the addend taken from the fuser's fill_const_value.
    AddRsqrt = OpSpec("add_rsqrt", MathOpType.SFPU_UNARY)
    # add_rsqrt_tile with every non-default template knob: rsqrt(x * ADD_RSQRT_INPUT_SCALE + addend),
    # fast_and_approx and typed_bf16_store set (helpers/sfpu_dispatch_constants.py).
    AddRsqrtScaled = OpSpec("add_rsqrt_scaled", MathOpType.SFPU_UNARY)
    # csa_index_remap on Int32 at a ROW_OFFSET of 0 and of CSA_INDEX_REMAP_ROW_OFFSET.
    CsaIndexRemap = OpSpec("csa_index_remap", MathOpType.SFPU_UNARY)
    CsaIndexRemapOffset = OpSpec("csa_index_remap_offset", MathOpType.SFPU_UNARY)
    Sigmoid = OpSpec("sigmoid", MathOpType.SFPU_UNARY)
    Sin = OpSpec("sine", MathOpType.SFPU_UNARY)
    Silu = OpSpec("silu", MathOpType.SFPU_UNARY)
    Signbit = OpSpec("signbit", MathOpType.SFPU_UNARY)
    Sqrt = OpSpec("sqrt", MathOpType.SFPU_UNARY)
    Square = OpSpec("square", MathOpType.SFPU_UNARY)
    Erfinv = OpSpec("erfinv", MathOpType.SFPU_UNARY)
    Heaviside = OpSpec("heaviside", MathOpType.SFPU_UNARY)
    Softshrink = OpSpec("softshrink", MathOpType.SFPU_UNARY)
    Softsign = OpSpec("softsign", MathOpType.SFPU_UNARY)
    Mish = OpSpec("mish", MathOpType.SFPU_UNARY)
    Selu = OpSpec("selu", MathOpType.SFPU_UNARY)
    I0 = OpSpec("i0", MathOpType.SFPU_UNARY)
    Rdiv = OpSpec("rdiv", MathOpType.SFPU_UNARY)
    Clamp = OpSpec("clamp", MathOpType.SFPU_UNARY)
    Hardtanh = OpSpec("hardtanh", MathOpType.SFPU_UNARY)
    Tanhshrink = OpSpec("tanhshrink", MathOpType.SFPU_UNARY)
    Floor = OpSpec("floor", MathOpType.SFPU_UNARY)
    Ceil = OpSpec("ceil", MathOpType.SFPU_UNARY)
    Trunc = OpSpec("trunc", MathOpType.SFPU_UNARY)
    Frac = OpSpec("frac", MathOpType.SFPU_UNARY)
    # Trigonometric / inverse / hyperbolic unary SFPU ops (shared harness).
    # cpp_enum_value must match the SfpuType enumerator name exactly.
    Tan = OpSpec("tan", MathOpType.SFPU_UNARY)
    Atan = OpSpec("atan", MathOpType.SFPU_UNARY)
    Asin = OpSpec("asin", MathOpType.SFPU_UNARY)
    Acos = OpSpec("acos", MathOpType.SFPU_UNARY)
    Sinh = OpSpec("sinh", MathOpType.SFPU_UNARY)
    Cosh = OpSpec("cosh", MathOpType.SFPU_UNARY)
    # round-half-to-even to integer (decimals = 0).
    Round = OpSpec("round", MathOpType.SFPU_UNARY)
    # Uniform [from, from + scale] generator from the per-lane PRNG; ignores its input.
    QuickGelu = OpSpec("quick_gelu", MathOpType.SFPU_UNARY)
    Rand = OpSpec("rand", MathOpType.SFPU_UNARY)
    # Comparison-to-zero unary SFPU ops. cpp_enum_value must exactly match the
    # SfpuType enumerator name so SFPU_UNARY_OPERATION = SfpuType::{value} resolves.
    EqualZero = OpSpec("equal_zero", MathOpType.SFPU_UNARY)
    NotEqualZero = OpSpec("not_equal_zero", MathOpType.SFPU_UNARY)
    LessThanZero = OpSpec("less_than_zero", MathOpType.SFPU_UNARY)
    GreaterThanZero = OpSpec("greater_than_zero", MathOpType.SFPU_UNARY)
    LessThanEqualZero = OpSpec("less_than_equal_zero", MathOpType.SFPU_UNARY)
    GreaterThanEqualZero = OpSpec("greater_than_equal_zero", MathOpType.SFPU_UNARY)
    # Swiglu is technically a binary SFPU op (gate+up → out), but because
    # Quasar lacks the llk_math_eltwise_binary_sfpu_* dispatcher, its test
    # harness runs through the unary SFPU path. We therefore register it as
    # SFPU_UNARY for the test-dispatch constant (SfpuType::swiglu). The
    # actual binary semantics are implemented by the C++ test source which
    # unpacks two input tiles into Dest and calls _calculate_swiglu_ with
    # three offsets directly.
    SfpuSwiGLU = OpSpec("swiglu", MathOpType.SFPU_UNARY)
    Tanh = OpSpec("tanh", MathOpType.SFPU_UNARY)
    # Typecast is dispatched by the (input, output) DataFormat pair rather than a
    # single op, but it maps to SfpuType::typecast and runs through the shared
    # unary-SFPU dispatch (see call_unary_sfpu_operation in sfpu_operations.h).
    Typecast = OpSpec("typecast", MathOpType.SFPU_UNARY)
    Threshold = OpSpec("threshold", MathOpType.SFPU_UNARY)
    ReluMax = OpSpec("relu_max", MathOpType.SFPU_UNARY)
    ReluMin = OpSpec("relu_min", MathOpType.SFPU_UNARY)
    Lrelu = OpSpec("lrelu", MathOpType.SFPU_UNARY)
    Erf = OpSpec("erf", MathOpType.SFPU_UNARY)
    Erfc = OpSpec("erfc", MathOpType.SFPU_UNARY)
    Expm1 = OpSpec("expm1", MathOpType.SFPU_UNARY)
    Cbrt = OpSpec("cbrt", MathOpType.SFPU_UNARY)
    I1 = OpSpec("i1", MathOpType.SFPU_UNARY)
    Sign = OpSpec("sign", MathOpType.SFPU_UNARY)
    TanhDerivative = OpSpec("tanh_derivative", MathOpType.SFPU_UNARY)
    # Legacy LUT variant of tanh'(x): 1 - tanh(x)^2 with tanh from the piecewise
    # LUT (distinct kernel path from the accurate sech2 TanhDerivative above).
    TanhDerivativeLut = OpSpec("tanh_derivative_lut", MathOpType.SFPU_UNARY)
    # Component-wise expm1 shared helper (used by ELU/CELU/SELU); distinct from the
    # standalone Expm1 kernel.
    Expm1Cw = OpSpec("expm1_cw", MathOpType.SFPU_UNARY)
    Hardmish = OpSpec("hardmish", MathOpType.SFPU_UNARY)
    Lgamma = OpSpec("lgamma", MathOpType.SFPU_UNARY)
    Digamma = OpSpec("digamma", MathOpType.SFPU_UNARY)
    Identity = OpSpec("identity", MathOpType.SFPU_UNARY)
    Prelu = OpSpec("prelu", MathOpType.SFPU_UNARY)
    Rpow = OpSpec("rpow", MathOpType.SFPU_UNARY)
    UnaryPower = OpSpec("power", MathOpType.SFPU_UNARY)
    UnaryPowerIterative = OpSpec("power_iterative", MathOpType.SFPU_UNARY)
    Fmod = OpSpec("fmod", MathOpType.SFPU_UNARY)
    Remainder = OpSpec("remainder", MathOpType.SFPU_UNARY)
    # calculate_remainder_uint32_scalar: unsigned x mod a fixed scalar. cpp_enum_value matches the
    # SfpuType enumerator.
    RemainderUint32 = OpSpec("remainder_uint32", MathOpType.SFPU_UNARY)
    # Tile-structural unary kernels: their result mixes a tile's elements in the pattern the SFPU
    # lane layout dictates (int_sum's partial column / row sums, tiled_prod's per-lane running
    # product). cpp_enum_value matches the SfpuType enumerator.
    SumIntCol = OpSpec("sum_int_col", MathOpType.SFPU_UNARY)
    SumIntRow = OpSpec("sum_int_row", MathOpType.SFPU_UNARY)
    TiledProd = OpSpec("tiled_prod", MathOpType.SFPU_UNARY)
    # (re, im) -> (-im, re) over interleaved complex values (even / odd columns).
    AltComplexRotate90 = OpSpec("alt_complex_rotate90", MathOpType.SFPU_UNARY)
    # softcap(x) = beta * tanh(x / beta). cpp_enum_value matches the SfpuType enumerator.
    Softcap = OpSpec("softcap", MathOpType.SFPU_UNARY)
    UnaryGt = OpSpec("unary_gt", MathOpType.SFPU_UNARY)
    UnaryLt = OpSpec("unary_lt", MathOpType.SFPU_UNARY)
    UnaryGe = OpSpec("unary_ge", MathOpType.SFPU_UNARY)
    UnaryLe = OpSpec("unary_le", MathOpType.SFPU_UNARY)
    # Equality/inequality against threshold 0.5 (see dedicated crafted-stimuli test).
    UnaryNe = OpSpec("unary_ne", MathOpType.SFPU_UNARY)
    UnaryEq = OpSpec("unary_eq", MathOpType.SFPU_UNARY)
    UnaryMax = OpSpec("unary_max", MathOpType.SFPU_UNARY)
    UnaryMin = OpSpec("unary_min", MathOpType.SFPU_UNARY)
    Polygamma = OpSpec("polygamma", MathOpType.SFPU_UNARY)
    Xielu = OpSpec("xielu", MathOpType.SFPU_UNARY)
    Hardshrink = OpSpec("hardshrink", MathOpType.SFPU_UNARY)
    Softplus = OpSpec("softplus", MathOpType.SFPU_UNARY)
    SigmoidAppx = OpSpec("sigmoid_appx", MathOpType.SFPU_UNARY)
    SqrtCustom = OpSpec("sqrt_custom", MathOpType.SFPU_UNARY)
    Add1 = OpSpec("add1", MathOpType.SFPU_UNARY)
    CastFp32ToFp16a = OpSpec("cast_fp32_to_fp16a", MathOpType.SFPU_UNARY)
    # isinf/isnan family: cpp_enum_value must match the SfpuType enumerator name
    # so SFPU_UNARY_OPERATION = SfpuType::{value} resolves.
    Isinf = OpSpec("isinf", MathOpType.SFPU_UNARY)
    Isposinf = OpSpec("isposinf", MathOpType.SFPU_UNARY)
    Isneginf = OpSpec("isneginf", MathOpType.SFPU_UNARY)
    Isnan = OpSpec("isnan", MathOpType.SFPU_UNARY)
    Isfinite = OpSpec("isfinite", MathOpType.SFPU_UNARY)
    AddInt32 = OpSpec("add_int32", MathOpType.SFPU_UNARY)
    SubInt32 = OpSpec("sub_int32", MathOpType.SFPU_UNARY)
    AbsInt32 = OpSpec("abs_int32", MathOpType.SFPU_UNARY)
    # Integer unary ops (int32/uint32/uint16). cpp_enum_value must match the
    # SfpuType enumerator name so SFPU_UNARY_OPERATION = SfpuType::{value} resolves.
    # Exercised through the dedicated integer harness (test_eltwise_unary_sfpu_int).
    LeftShift = OpSpec("left_shift", MathOpType.SFPU_UNARY)
    RightShift = OpSpec("right_shift", MathOpType.SFPU_UNARY)
    UnaryMaxInt32 = OpSpec("unary_max_int32", MathOpType.SFPU_UNARY)
    UnaryMinInt32 = OpSpec("unary_min_int32", MathOpType.SFPU_UNARY)
    UnaryMaxUint32 = OpSpec("unary_max_uint32", MathOpType.SFPU_UNARY)
    UnaryMinUint32 = OpSpec("unary_min_uint32", MathOpType.SFPU_UNARY)
    BitwiseNot = OpSpec("bitwise_not", MathOpType.SFPU_UNARY)
    # Unary bitwise with a fixed scalar (calculate_sfpu_unary_bitwise) and scalar - x
    # (calculate_rsub_scalar_int32), Int32. cpp_enum_value matches the SfpuType enumerator.
    UnaryBitwiseAnd = OpSpec("bitwise_and", MathOpType.SFPU_UNARY)
    UnaryBitwiseOr = OpSpec("bitwise_or", MathOpType.SFPU_UNARY)
    UnaryBitwiseXor = OpSpec("bitwise_xor", MathOpType.SFPU_UNARY)
    RsubScalarInt32 = OpSpec("rsub_scalar_int32", MathOpType.SFPU_UNARY)
    # logical_not(x) = (x == 0) ? 1 : 0, exercised on the float (DEFAULT-layout)
    # path. cpp_enum_value must match the SfpuType enumerator name.
    # NOTE: main added `LogicalNot` with the same cpp value; keep both so
    # references to either name resolve (equal values alias in Python enums).
    LogicalNot = OpSpec("logical_not_unary", MathOpType.SFPU_UNARY)
    LogicalNotUnary = OpSpec("logical_not_unary", MathOpType.SFPU_UNARY)
    TopKLocalSort = OpSpec("topk_local_sort", MathOpType.SFPU_UNARY)
    TopKMerge = OpSpec("topk_merge", MathOpType.SFPU_UNARY)
    TopKRebuild = OpSpec("topk_rebuild", MathOpType.SFPU_UNARY)
    TopKDefuse = OpSpec("topk_defuse", MathOpType.SFPU_UNARY)
    # =============================================================================
    # SFPU BINARY OPERATIONS
    # =============================================================================
    SfpuElwadd = OpSpec("ADD", MathOpType.SFPU_BINARY)
    SfpuElwLeftShift = OpSpec("LSHFT", MathOpType.SFPU_BINARY)
    SfpuElwLogicalRightShift = OpSpec("LOGICAL_RSHFT", MathOpType.SFPU_BINARY)
    SfpuElwmul = OpSpec("MUL", MathOpType.SFPU_BINARY)
    SfpuElwRightShift = OpSpec("RSHFT", MathOpType.SFPU_BINARY)
    SfpuElwsub = OpSpec("SUB", MathOpType.SFPU_BINARY)
    SfpuXlogy = OpSpec("XLOGY", MathOpType.SFPU_BINARY)
    SfpuNextafter = OpSpec("NEXTAFTER", MathOpType.SFPU_BINARY)
    SfpuNextafterBf16 = OpSpec("NEXTAFTER_BF16", MathOpType.SFPU_BINARY)
    SfpuAddTopRow = OpSpec("ADD_TOP_ROW", MathOpType.SFPU_BINARY)
    SfpuElwdiv = OpSpec("DIV", MathOpType.SFPU_BINARY)
    SfpuElwrsub = OpSpec("RSUB", MathOpType.SFPU_BINARY)
    SfpuElwpow = OpSpec("POW", MathOpType.SFPU_BINARY)
    SfpuLogaddexp = OpSpec("LOGADDEXP", MathOpType.SFPU_BINARY)
    SfpuLogaddexp2 = OpSpec("LOGADDEXP2", MathOpType.SFPU_BINARY)
    # Fuser-only binary form of reshuffle_rows with a fixed mask (in1 = in0 + 1, out = in1).
    SfpuReshuffleRows = OpSpec("RESHUFFLE_ROWS", MathOpType.SFPU_BINARY)
    SfpuElwmulInt = OpSpec("MUL", MathOpType.SFPU_BINARY_INT)
    SfpuGtInt = OpSpec("GT_INT", MathOpType.SFPU_BINARY_INT)
    SfpuLtInt = OpSpec("LT_INT", MathOpType.SFPU_BINARY_INT)
    SfpuLeInt = OpSpec("LE_INT", MathOpType.SFPU_BINARY_INT)
    SfpuGeInt = OpSpec("GE_INT", MathOpType.SFPU_BINARY_INT)
    SfpuElwLt = OpSpec("LT", MathOpType.SFPU_BINARY)
    SfpuElwGt = OpSpec("GT", MathOpType.SFPU_BINARY)
    SfpuElwLe = OpSpec("LE", MathOpType.SFPU_BINARY)
    SfpuElwGe = OpSpec("GE", MathOpType.SFPU_BINARY)
    SfpuElwEq = OpSpec("EQ", MathOpType.SFPU_BINARY)
    SfpuElwNe = OpSpec("NE", MathOpType.SFPU_BINARY)
    # Binary SFPU kernels wired up for functional coverage (no dedicated production
    # BinaryOp; the enum values live at the end of ckernel::BinaryOp).
    SfpuBinaryMax = OpSpec("MAX", MathOpType.SFPU_BINARY)
    SfpuBinaryMin = OpSpec("MIN", MathOpType.SFPU_BINARY)
    SfpuBinaryFmod = OpSpec("FMOD", MathOpType.SFPU_BINARY)
    SfpuBinaryRemainder = OpSpec("REMAINDER", MathOpType.SFPU_BINARY)
    SfpuBitwiseAnd = OpSpec("BITWISE_AND", MathOpType.SFPU_BINARY)
    SfpuBitwiseOr = OpSpec("BITWISE_OR", MathOpType.SFPU_BINARY)
    SfpuBitwiseXor = OpSpec("BITWISE_XOR", MathOpType.SFPU_BINARY)
    SfpuDivInt32 = OpSpec("DIV_INT32", MathOpType.SFPU_BINARY)
    SfpuDivInt32Floor = OpSpec("DIV_INT32_FLOOR", MathOpType.SFPU_BINARY)
    # add_int of ckernel_sfpu_int_sum.h: Dest tile in0 += the tile after it, in place.
    SfpuIntSumAdd = OpSpec("INT_SUM_ADD", MathOpType.SFPU_BINARY)
    # Fused GLU activations over (gate, up): silu(min(gate, limit)) * clamp(up, -limit, limit) and
    # SiTU-GLU (softcapped gate * sigmoid(gate) * softcapped up).
    SfpuClampedSiluGlu = OpSpec("CLAMPED_SILU_GLU", MathOpType.SFPU_BINARY)
    SfpuSiluGlu = OpSpec("SILU_GLU", MathOpType.SFPU_BINARY)
    SfpuSituGlu = OpSpec("SITU_GLU", MathOpType.SFPU_BINARY)
    SfpuGcd = OpSpec("GCD", MathOpType.SFPU_BINARY)
    SfpuLcm = OpSpec("LCM", MathOpType.SFPU_BINARY)
    SfpuRsubInt32 = OpSpec("RSUB_INT32", MathOpType.SFPU_BINARY)
    SfpuMask = OpSpec("MASK", MathOpType.SFPU_BINARY)
    # The other two entry points of ckernel_sfpu_mask.h: calculate_mask_posinf fills +inf
    # where the float mask is zero, calculate_int_mask zeroes Int32 data where the mask is 0.
    SfpuMaskPosinf = OpSpec("MASK_POSINF", MathOpType.SFPU_BINARY)
    SfpuGegluTanh = OpSpec("GEGLU_TANH", MathOpType.SFPU_BINARY)
    # DeepSeek-V4 MoE gate: key = sqrt(softplus(x)) + bias, x = in0, bias = in1. The kernel writes
    # the score over in0 and the key over in1, whatever the out index says.
    SfpuMoeGateSqrtSoftplusAddBias = OpSpec(
        "MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS", MathOpType.SFPU_BINARY
    )
    SfpuIntMask = OpSpec("INT_MASK", MathOpType.SFPU_BINARY)
    SfpuAtan2 = OpSpec("ATAN2", MathOpType.SFPU_BINARY)
    SfpuCopyDest = OpSpec("COPY_DEST", MathOpType.SFPU_BINARY)
    # copy_dest_rows / copy_dest_row with fixed band / row pairs (COPY_DEST_ROWS_FUSER_BANDS /
    # COPY_DEST_ROW_FUSER_ROWS in golden_generators.py), src0 -> dest.
    SfpuCopyDestRows = OpSpec("COPY_DEST_ROWS", MathOpType.SFPU_BINARY)
    SfpuCopyDestRow = OpSpec("COPY_DEST_ROW", MathOpType.SFPU_BINARY)
    SfpuMulInt32 = OpSpec("MUL_INT32", MathOpType.SFPU_BINARY)
    SfpuMulSmShift23 = OpSpec("MUL_SM_SHIFT23", MathOpType.SFPU_BINARY)
    SfpuIsclose = OpSpec("ISCLOSE", MathOpType.SFPU_BINARY)
    SfpuIscloseEqualNan = OpSpec("ISCLOSE_EQNAN", MathOpType.SFPU_BINARY)
    SfpuLogsigmoid = OpSpec("LOGSIGMOID", MathOpType.SFPU_BINARY)
    SfpuQuant = OpSpec("QUANT", MathOpType.SFPU_BINARY)
    SfpuRequant = OpSpec("REQUANT", MathOpType.SFPU_BINARY)
    SfpuDequant = OpSpec("DEQUANT", MathOpType.SFPU_BINARY)
    # The 8-bit quant entry points of quantization.h: uint8 / int8 output and int8 input.
    # Named after the compute-API *_tile_init wrapper each one mirrors.
    SfpuQuantUint8 = OpSpec("QUANT_UINT8", MathOpType.SFPU_BINARY)
    SfpuQuantInt8 = OpSpec("QUANT_INT8", MathOpType.SFPU_BINARY)
    SfpuRequantUint8 = OpSpec("REQUANT_UINT8", MathOpType.SFPU_BINARY)
    SfpuRequantInt8 = OpSpec("REQUANT_INT8", MathOpType.SFPU_BINARY)
    SfpuRequantInt8In = OpSpec("REQUANT_INT8_IN", MathOpType.SFPU_BINARY)
    SfpuRequantInt8InUint8Out = OpSpec(
        "REQUANT_INT8_IN_UINT8_OUT", MathOpType.SFPU_BINARY
    )
    SfpuRequantInt8InInt8Out = OpSpec(
        "REQUANT_INT8_IN_INT8_OUT", MathOpType.SFPU_BINARY
    )
    SfpuDequantInt8 = OpSpec("DEQUANT_INT8", MathOpType.SFPU_BINARY)
    SfpuFloatToInt32Positive = OpSpec("FLOAT_TO_INT32_POSITIVE", MathOpType.SFPU_BINARY)
    # Integer / format-typed binary SFPU ops. cpp_enum_value matches the BinaryOp
    # enumerator (and, lowercased, the SfpuType) so both the dispatch and the coverage
    # guard resolve.
    SfpuEqInt = OpSpec("EQ_INT", MathOpType.SFPU_BINARY)
    SfpuNeInt = OpSpec("NE_INT", MathOpType.SFPU_BINARY)
    SfpuMaxInt32 = OpSpec("MAX_INT32", MathOpType.SFPU_BINARY)
    SfpuMinInt32 = OpSpec("MIN_INT32", MathOpType.SFPU_BINARY)
    SfpuMaxUint32 = OpSpec("MAX_UINT32", MathOpType.SFPU_BINARY)
    SfpuMinUint32 = OpSpec("MIN_UINT32", MathOpType.SFPU_BINARY)
    SfpuRemainderInt32 = OpSpec("REMAINDER_INT32", MathOpType.SFPU_BINARY)
    SfpuRemainderUint32 = OpSpec("REMAINDER_UINT32", MathOpType.SFPU_BINARY)
    SfpuLgammaStirlingFp32 = OpSpec("LGAMMA_STIRLING_FP32", MathOpType.SFPU_BINARY)
    SfpuFmodInt32 = OpSpec("FMOD_INT32", MathOpType.SFPU_BINARY)
    # Fused BF16 backward kernels (<op>_bw_tile): x at src0, grad at src1 = src0 + 1, result
    # in place at src0. Golden: torch autograd in float64 at TT-NN's fitted parameters.
    SfpuAbsBw = OpSpec("ABS_BW", MathOpType.SFPU_BINARY)
    SfpuAcosBw = OpSpec("ACOS_BW", MathOpType.SFPU_BINARY)
    SfpuAsinBw = OpSpec("ASIN_BW", MathOpType.SFPU_BINARY)
    SfpuAsinhBw = OpSpec("ASINH_BW", MathOpType.SFPU_BINARY)
    SfpuAtanhBw = OpSpec("ATANH_BW", MathOpType.SFPU_BINARY)
    SfpuCoshBw = OpSpec("COSH_BW", MathOpType.SFPU_BINARY)
    SfpuEluBw = OpSpec("ELU_BW", MathOpType.SFPU_BINARY)
    SfpuErfBw = OpSpec("ERF_BW", MathOpType.SFPU_BINARY)
    SfpuErfinvBw = OpSpec("ERFINV_BW", MathOpType.SFPU_BINARY)
    SfpuExp2Bw = OpSpec("EXP2_BW", MathOpType.SFPU_BINARY)
    SfpuExpm1Bw = OpSpec("EXPM1_BW", MathOpType.SFPU_BINARY)
    SfpuHardshrinkBw = OpSpec("HARDSHRINK_BW", MathOpType.SFPU_BINARY)
    SfpuHardsigmoidBw = OpSpec("HARDSIGMOID_BW", MathOpType.SFPU_BINARY)
    SfpuHardswishBw = OpSpec("HARDSWISH_BW", MathOpType.SFPU_BINARY)
    SfpuHardtanhBw = OpSpec("HARDTANH_BW", MathOpType.SFPU_BINARY)
    SfpuLeakyReluBw = OpSpec("LEAKY_RELU_BW", MathOpType.SFPU_BINARY)
    SfpuLogBw = OpSpec("LOG_BW", MathOpType.SFPU_BINARY)
    SfpuLog10Bw = OpSpec("LOG10_BW", MathOpType.SFPU_BINARY)
    SfpuLog1pBw = OpSpec("LOG1P_BW", MathOpType.SFPU_BINARY)
    SfpuLog2Bw = OpSpec("LOG2_BW", MathOpType.SFPU_BINARY)
    SfpuLogSigmoidBw = OpSpec("LOG_SIGMOID_BW", MathOpType.SFPU_BINARY)
    SfpuLogitBw = OpSpec("LOGIT_BW", MathOpType.SFPU_BINARY)
    SfpuMultigammalnBw = OpSpec("MULTIGAMMALN_BW", MathOpType.SFPU_BINARY)
    SfpuReciprocalBw = OpSpec("RECIPROCAL_BW", MathOpType.SFPU_BINARY)
    SfpuReluBw = OpSpec("RELU_BW", MathOpType.SFPU_BINARY)
    SfpuRelu6Bw = OpSpec("RELU6_BW", MathOpType.SFPU_BINARY)
    SfpuRsqrtBw = OpSpec("RSQRT_BW", MathOpType.SFPU_BINARY)
    SfpuSeluBw = OpSpec("SELU_BW", MathOpType.SFPU_BINARY)
    SfpuSigmoidBw = OpSpec("SIGMOID_BW", MathOpType.SFPU_BINARY)
    SfpuSiluBw = OpSpec("SILU_BW", MathOpType.SFPU_BINARY)
    SfpuSinhBw = OpSpec("SINH_BW", MathOpType.SFPU_BINARY)
    SfpuSoftplusBw = OpSpec("SOFTPLUS_BW", MathOpType.SFPU_BINARY)
    SfpuSoftshrinkBw = OpSpec("SOFTSHRINK_BW", MathOpType.SFPU_BINARY)
    SfpuSqrtBw = OpSpec("SQRT_BW", MathOpType.SFPU_BINARY)
    SfpuSquareBw = OpSpec("SQUARE_BW", MathOpType.SFPU_BINARY)
    SfpuTanhBw = OpSpec("TANH_BW", MathOpType.SFPU_BINARY)

    # =============================================================================
    # SFPU TERNARY OPERATIONS
    # =============================================================================
    SfpuWhere = OpSpec("where", MathOpType.SFPU_TERNARY)
    TTNNWhere = SfpuWhere
    SfpuAddcmul = OpSpec("addcmul", MathOpType.SFPU_TERNARY)
    SfpuAddcdiv = OpSpec("addcdiv", MathOpType.SFPU_TERNARY)
    SfpuLerp = OpSpec("lerp", MathOpType.SFPU_TERNARY)
    SfpuMac = OpSpec("mac", MathOpType.SFPU_TERNARY)
    SfpuSnakeBeta = OpSpec("snake_beta", MathOpType.SFPU_TERNARY)
    # lgamma_adjusted_tile: reflection step of ttnn.lgamma (SfpuType::lgamma, ternary arm).
    SfpuLgammaAdjusted = OpSpec("lgamma", MathOpType.SFPU_TERNARY)

    # =============================================================================
    # SFPU FLOAT UNARY-WITH-SCALAR BINOPS
    # =============================================================================
    ScalarAdd = OpSpec("ADD", MathOpType.SFPU_BINOP_SCALAR)
    ScalarSub = OpSpec("SUB", MathOpType.SFPU_BINOP_SCALAR)
    ScalarMul = OpSpec("MUL", MathOpType.SFPU_BINOP_SCALAR)
    ScalarDiv = OpSpec("DIV", MathOpType.SFPU_BINOP_SCALAR)
    ScalarRsub = OpSpec("RSUB", MathOpType.SFPU_BINOP_SCALAR)

    # =============================================================================
    # REDUCE OPERATIONS
    # =============================================================================
    ReduceColumn = OpSpec("REDUCE_COL", MathOpType.REDUCE)
    ReduceRow = OpSpec("REDUCE_ROW", MathOpType.REDUCE)
    ReduceScalar = OpSpec("REDUCE_SCALAR", MathOpType.REDUCE)

    # =============================================================================
    # PROPERTIES AND UTILITY METHODS
    # =============================================================================
    @property
    def cpp_enum_value(self):
        """Get the C++ enum value for this operation."""
        return self.value.cpp_enum_value

    @property
    def operation_type(self):
        """Get the operation type for this operation."""
        return self.value.operation_type

    @classmethod
    def _get_operations_by_type(cls, op_type: MathOpType):
        """Get all operations of a specific type."""
        return {op for op in cls if op.operation_type == op_type}

    @classmethod
    def get_fpu_binary_operations(cls):
        """Get all FPU binary operations."""
        return cls._get_operations_by_type(MathOpType.FPU_BINARY)

    @classmethod
    def get_sfpu_unary_operations(cls):
        """Get all SFPU unary operations."""
        return cls._get_operations_by_type(MathOpType.SFPU_UNARY)

    @classmethod
    def get_sfpu_binary_operations(cls):
        """Get all SFPU binary operations."""
        return cls._get_operations_by_type(MathOpType.SFPU_BINARY)

    @classmethod
    def get_sfpu_ternary_operations(cls):
        """Get all SFPU ternary operations."""
        return cls._get_operations_by_type(MathOpType.SFPU_TERNARY)

    @classmethod
    def get_sfpu_binop_scalar_operations(cls):
        """Get all SFPU float unary-with-scalar binop operations."""
        return cls._get_operations_by_type(MathOpType.SFPU_BINOP_SCALAR)

    @classmethod
    def get_reduce_operations(cls):
        """Get all reduce operations."""
        return cls._get_operations_by_type(MathOpType.REDUCE)


SFPU_UNARY_OPERATIONS = MathOperation.get_sfpu_unary_operations()
SFPU_BINARY_OPERATIONS = MathOperation.get_sfpu_binary_operations()
SFPU_TERNARY_OPERATIONS = MathOperation.get_sfpu_ternary_operations()
SFPU_BINOP_SCALAR_OPERATIONS = MathOperation.get_sfpu_binop_scalar_operations()
FPU_BINARY_OPERATIONS = MathOperation.get_fpu_binary_operations()
REDUCE_OPERATIONS = MathOperation.get_reduce_operations()


class ReduceDimension(Enum):
    Column = "REDUCE_COL"
    Row = "REDUCE_ROW"
    Scalar = "REDUCE_SCALAR"

    @property
    def cpp_enum_value(self):
        return f"ReduceDim::{self.value}"


class ReducePool(Enum):
    Max = "MAX"
    Min = "MIN"
    Sum = "SUM"
    Average = "AVG"
    Prod = "PROD"

    @property
    def cpp_enum_value(self):
        return f"PoolType::{self.value}"


class DataLayout(Enum):
    """How a tile's rows sit in Dest, ``ckernel::DataLayout``: tilized faces, or
    the tile's 32 rows one after another."""

    TILE = "TILE"
    ROW_MAJOR = "ROW_MAJOR"


class BcastKernel(IntEnum):
    """The entry points of ``ckernel_sfpu_binary_bcast.h``, in the order of the
    ``BCAST_KERNEL_*`` constants in ``quasar/sfpu_binary_bcast_quasar_test.cpp``.

    One source of truth for the Python side: :class:`SFPU_BCAST_KERNEL` and the test's
    ``KERNELS`` table both name members here instead of repeating the bare index. Keep the
    values in step with that C++ list. Its ``static_assert`` only checks the upper bound, so a
    wrong index runs a different kernel without failing.
    """

    COL_FULL = 0
    COL_ROWS_0_15 = 1
    COL_BAND = 2
    NORMALIZE_COL = 3
    NORMALIZE_COL_TWO_TILES = 4
    RESIDUAL_NORMALIZE_COL = 5
    NORMALIZE_SCALAR = 6


class ReduceOrder(Enum):
    """Order of the chained SFPU reduce passes in sources/sfpu_reduce_multidim_test.cpp, all under one
    shared init_reduce. Mirrors the REDUCE_ORDER_* constants there."""

    ColRow = 0  # column, then row: the multi-axis lowering (ttir.max dim=[1,2])
    RowCol = 1  # row, then column: a column reduce after a row reduce (MAX/MIN only)
    ColRowCol = 2  # column, row, column: both transitions in one kernel (MAX/MIN only)


class DestAccumulation(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


DEST_ACC_MODES = [DestAccumulation.No, DestAccumulation.Yes]


class L1Accumulation(Enum):
    Yes = 1
    No = 0

    @property
    def cpp_enum_value(self):
        return str(self.value)


class PackL1AccDst(Enum):
    """L1 tile each Dest tile of a block packs into (the C++ ``PackL1AccDst`` mirrors the Python enum).

    PerTile packs every Dest tile into its own L1 tile. SameTile packs every Dest tile of a block
    into the block's one L1 tile: the first pack overwrites it, the rest accumulate into it.
    """

    PerTile = "PerTile"
    SameTile = "SameTile"


class StochasticRounding(Enum):
    No = "StochRndType::None"
    Fpu = "StochRndType::Fpu"
    Pack = "StochRndType::Pack"
    All = "StochRndType::All"


class PackReconfig(Enum):
    """Packer state rewritten before every block of a pack loop; L1Acc also runs functionally (test_pack_l1_acc_reconfig)."""

    No = "No"
    DataFormat = "DataFormat"
    L1Acc = "L1Acc"
    Relu = "Relu"


class PackBlockMethod(Enum):
    """How the tiny-tile block test packs one DEST block to L1 (Blackhole only)."""

    BlockContiguous = "BlockContiguous"
    # Two calls per block with no re-init: the first tile, then the other n - 1 (odd counts, varying num_tiles).
    BlockContiguousSplit = "BlockContiguousSplit"
    PerTile = "PerTile"


class PackerReluType(Enum):
    """
    Relu activation function types for packer operations.
    """

    NoRelu = "NO_RELU"
    ZeroRelu = "ZERO_RELU"
    MinThresholdRelu = "MIN_THRESHOLD_RELU"
    MaxThresholdRelu = "MAX_THRESHOLD_RELU"

    @property
    def cpp_enum_value(self):
        return f"ReluType::{self.value}"

    @property
    def bits(self) -> int:
        return _PACKER_RELU_BITS[self.value]

    @classmethod
    def from_bits(cls, bits: int) -> "PackerReluType":
        return cls(_PACKER_RELU_BITS_INV[bits])


_PACKER_RELU_BITS = {
    "NO_RELU": 0,
    "ZERO_RELU": 1,
    "MIN_THRESHOLD_RELU": 2,
    "MAX_THRESHOLD_RELU": 3,
}
_PACKER_RELU_BITS_INV = {v: k for k, v in _PACKER_RELU_BITS.items()}


def pack_relu_config(mode: "PackerReluType", threshold_bits: int) -> int:
    """Pack ReLU mode (2 bits) and threshold (16 bits) into a 32-bit config word."""
    return (mode.bits & 0x3) | ((threshold_bits & 0xFFFF) << 16)


def relu_config_word(
    relu_type: "PackerReluType", threshold: float, pack_src: DataFormat
) -> int:
    """The RELU_CONFIG word of `relu_type` at `threshold`, for a packer whose
    source is `pack_src`. Only the threshold relus carry the threshold, as a
    Float16 for a Float16 or Bfp8 source and as the top half of its fp32
    word otherwise, which the kernel widens back for a 32-bit Dest."""
    if relu_type not in (
        PackerReluType.MinThresholdRelu,
        PackerReluType.MaxThresholdRelu,
    ):
        return pack_relu_config(relu_type, 0)
    if pack_src in (DataFormat.Float16, DataFormat.Bfp8):
        bits = torch.tensor(threshold, dtype=torch.float16).view(torch.int16).item()
    else:
        bits = (
            torch.tensor(threshold, dtype=torch.float32).view(torch.int32).item() >> 16
        )
    return pack_relu_config(relu_type, bits)


class Haloize(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class ApproximationMode(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class SfpuImpl(Enum):
    """Which implementation runs an SFPU op (ckernel::sfpu::SfpuImpl); never changes the math."""

    Sfpi = "Sfpi"
    LoadMacro = "LoadMacro"
    Tti = "Tti"


class DstRoundingMode(Enum):
    """Mirrors ckernel::DstRoundingMode — how a float32 SFPU result is narrowed
    on store into a bf16 DEST."""

    Default = "Default"
    NearestEven = "NearestEven"

    @property
    def cpp_enum_value(self):
        return f"ckernel::DstRoundingMode::{self.value}"


class Transpose(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class MathFidelity(Enum):
    LoFi = 0
    HiFi2 = 2
    HiFi3 = 3
    HiFi4 = 4

    @property
    def cpp_enum_value(self):
        return f"ckernel::MathFidelity::{self.name}"


ALL_MATH_FIDELITIES = [
    MathFidelity.LoFi,
    MathFidelity.HiFi2,
    MathFidelity.HiFi3,
    MathFidelity.HiFi4,
]


class DestSync(Enum):
    Half = "SyncHalf"
    Full = "SyncFull"

    @property
    def cpp_enum_value(self):
        return f"DstSync::{self.value}"


class CustomMmDestLayout(Enum):
    """Where custom_mm puts its output tiles in DEST; the values of ckernel::CustomMmDestLayout."""

    Default = 0
    DefaultSplitAcc = 1
    Dense = 2
    DenseSplitAcc = 3
    Compact = 4

    @property
    def split_acc(self):
        return self in (
            CustomMmDestLayout.DefaultSplitAcc,
            CustomMmDestLayout.DenseSplitAcc,
        )

    @property
    def tile_rows(self):
        """DEST rows from one output tile to the next, as custom_mm_tile_rows."""
        if self in (CustomMmDestLayout.Dense, CustomMmDestLayout.DenseSplitAcc):
            return 32
        return 16 if self == CustomMmDestLayout.Compact else 64


class NarrowTile(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class PartialFace(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class EnforceFP32Accumulation(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class ClearFP32DstAcc(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class AccToDest(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class UnpackToDest(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class Tilize(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()

    @property
    def pack_mode_value(self) -> str:
        return "PackMode::Tilize" if self == Tilize.Yes else "PackMode::Default"


class FastMode(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class StableSort(Enum):
    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class FusedSort(Enum):
    """Fused-key stable topk: [bf16|u16] packed keys sorted by the unstable network."""

    Yes = True
    No = False

    @property
    def cpp_enum_value(self):
        return str(self.value).lower()


class Mailboxes(Enum):
    Unpacker = 0x1FFB8
    Math = Unpacker + 4
    Packer = Unpacker + 8


class MailboxesCoverage(Enum):
    Unpacker = 0x6DFB8
    Math = Unpacker + 4
    Packer = Unpacker + 8


class MailboxesQuasar(Enum):
    Unpacker = 0x1FFB8
    Math = Unpacker + 4
    Packer = Unpacker + 8
    Sfpu = Unpacker + 12


class MailboxesCoverageQuasar(Enum):
    Unpacker = 0x6DFB8
    Math = Unpacker + 4
    Packer = Unpacker + 8
    Sfpu = Unpacker + 12


format_tile_sizes = {
    DataFormat.Bfp8_b: 1088,
    DataFormat.Bfp4_b: 576,
    DataFormat.Bfp2_b: 320,
    DataFormat.Float16: 2048,
    DataFormat.Float16_b: 2048,
    DataFormat.Float32: 4096,
    DataFormat.Int32: 4096,
    DataFormat.Tf32: 3072,  # 3 bytes * 1024 elements
    DataFormat.UInt32: 4096,
    DataFormat.Int16: 2048,
    DataFormat.UInt16: 2048,
    DataFormat.Int8: 1024,  # 1 byte * 1024 elements
    DataFormat.UInt8: 1024,  # 1 byte * 1024 elements
    DataFormat.Int4: 512,  # 0.5 byte * 1024 elements
    DataFormat.UInt4: 512,  # 0.5 byte * 1024 elements
    # MX formats: 1 byte per element + 1 scale (8 bits) per 32 elements
    # 1024 elements = 32 blocks × (1 scale + 32 elements) = 1056 bytes
    DataFormat.MxFp8R: 1056,
    DataFormat.MxFp8P: 1056,
    # MXFp4 half byte per element + 1 scale (8 bits) per 32 elements
    # 1024 elements = 32 blocks × (1 scale + 16 bytes of FP4 data) = 544 bytes
    DataFormat.MxFp4: 544,
    # MxInt8: 1 byte per element + 1 scale (8 bits) per 32 elements
    # 1024 elements = 32 blocks × (1 scale + 32 bytes of INT8 data) = 1056 bytes
    DataFormat.MxInt8: 1056,
    # MxInt4: half byte per element (2 packed per byte) + 1 scale per 32 elements
    # 1024 elements = 32 blocks × (1 scale + 16 bytes of INT4 data) = 544 bytes
    DataFormat.MxInt4: 544,
    # MxInt2: quarter byte per element (4 packed per byte) + 1 scale per 32 elements
    # 1024 elements = 32 blocks × (1 scale + 8 bytes of INT2 data) = 288 bytes
    DataFormat.MxInt2: 288,
    DataFormat.Fp8_e4m3: 1024,  # 1 byte per element, no exponent section
}


class BroadcastType(Enum):
    """
    Enum for broadcast types in LLK kernels.
    """

    None_ = "NONE"
    Column = "COL"
    Row = "ROW"
    Scalar = "SCALAR"

    @property
    def cpp_enum_value(self):
        return f"BroadcastType::{self.value}"


class EltwiseBinaryReuseDestType(Enum):
    """
    Enum for destination reuse types in elementwise binary ops.
    """

    NONE = "NONE"
    DEST_TO_SRCA = "DEST_TO_SRCA"
    DEST_TO_SRCB = "DEST_TO_SRCB"

    @property
    def cpp_enum_value(self):
        return f"EltwiseBinaryReuseDestType::{self.value}"


class DataCopyType(Enum):
    A2D = "A2D"
    B2D = "B2D"

    @property
    def cpp_enum_value(self):
        return f"DataCopyType::{self.value}"


class BlocksCalculationAlgorithm(Enum):
    """
    Enum for block processing algorithms in LLK kernels.
    """

    Standard = "STANDARD"
    Tilize = "TILIZE"
    Untilize = "UNTILIZE"


class PackUntilizeBenchmark(str, Enum):
    Functional = "functional"
    Standard = "standard"
    FastUntilizeBaseline = "fast_untilize_baseline"

    def __str__(self):
        return self.value


class PerfRunType(Enum):
    L1_TO_L1 = 1
    UNPACK_ISOLATE = 2
    MATH_ISOLATE = 3
    PACK_ISOLATE = 4
    SFPU_ISOLATE = 5


# Single pytest case runs every PerfRunType so the module CSV has one
# homogeneous schema (mean/TEXT_SIZE columns for all modes in each row).
# Pass as a nested list so @parametrize yields one value: the full mode list.
PERF_RUN_TYPES_QUASAR = [
    [
        PerfRunType.L1_TO_L1,
        PerfRunType.UNPACK_ISOLATE,
        PerfRunType.MATH_ISOLATE,
        PerfRunType.PACK_ISOLATE,
    ],
]

# 4-TRISC tests also measure SFPU_ISOLATE. Keep separate so 3-TRISC schemas stay unchanged.
PERF_RUN_TYPES_QUASAR_4_TRISC = [
    PERF_RUN_TYPES_QUASAR[0] + [PerfRunType.SFPU_ISOLATE],
]
PERF_LOOP_FACTOR_QUASAR = 32


# ******** QUASAR specific ********
class UnpackerEngine(Enum):
    """
    Enum for unpacker engine selection.
    """

    UnpA = "UNP_A"
    UnpB = "UNP_B"
    UnpS = "UNP_S"
    UnpDest = "UNP_DEST"


class ReluConfig(Enum):
    NoRelu = 0
    ZeroRelu = 1


class GatedReduceScale(IntFlag):
    """Independent input/output scaling flags for gated-reduce tests."""

    None_ = 0
    Gate = 1
    Up = 2
    Out = 4
    All = Gate | Up | Out


class SdpaOp(Enum):
    """Selects which body of llk_sfpu/ckernel_sfpu_sdpa.h the sfpu_sdpa test drives."""

    RecipIter = (
        1  # calculate_recip_first_column<is_fp32_dest_acc_en>, sfpu_reciprocal_iter
    )
    ExpAccurate = 2  # calculate_exponential_first_column<true,  scale>
    ExpPoly = 3  # calculate_exponential_first_column<false, scale>
    Softplus = 4  # calculate_softplus_first_column
    Correction = 5  # calculate_fused_max_sub_exp_add_tile
    # calculate_exponential_polynomial<true, 4, degree, ...>, called directly. One member per
    # degree, so the degree rides in sdpa_op rather than in a CSV column of its own.
    ExpPolyDeg1 = 6
    ExpPolyDeg2 = 7
    ExpPolyDeg3 = 8
    ExpPolyDeg4 = 9


class SdpaFwOp(Enum):
    """Selects which body of llk_sfpu/ckernel_sfpu_sdpa_fw.h the sfpu_sdpa_fw test drives."""

    Recip = 0  # calculate_sdpa_fw_recip_first_column, sfpu_reciprocal_iter<2> or <1> plus bf16 round
    Exp = 1  # calculate_exponential_first_column<scale>, _ckernel_sfpu_exp_accurate_


class TopKSortDirection(Enum):
    Descending = 0
    Ascending = 1


class TopKXLIndexOp(Enum):
    RowMajor = 0
    Separate = 1
    RemoveMsb = 2


class TopKXLChunkBaseMode(Enum):
    Static = 0
    UpperStatic = 1
    Runtime = 2


class TopKXLSortMode(Enum):
    """Which local-sort entry point the topk_xl kernel calls."""

    Dispatch = 0
    Generic = 1
    EarlyExitK64 = 2
    Columns = 3


class VectorMode(Enum):
    """Mirrors ckernel::VectorMode in tt_llk_quasar/llk_lib/llk_defs.h.

    Selects which faces an SFPU dispatch processes:
      * ``None_``: invoke the SFPU kernel once with no face advances (covers face 0 only).
      * ``R``: faces 0 and 1 (top face-row of the tile).
      * ``C``: faces 0 and 2 (left face-column of the tile).
      * ``RC``: all four faces — the default.
    """

    None_ = 0
    R = 1
    C = 2
    RC = 4

    @property
    def cpp_enum_value(self):
        return (
            f"ckernel::VectorMode::{'None' if self == VectorMode.None_ else self.name}"
        )


class GoldenType(Enum):
    L1_GOLDEN = "L1_GOLDEN"
    MASTER_GOLDEN = "MASTER_GOLDEN"


# *********************************
