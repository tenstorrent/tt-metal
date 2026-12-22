# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import math
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pytest
import torch
from helpers.constraints import is_valid_quasar_fpu_path
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    Abs,
    Clamp,
    Cumsum,
    Dropout,
    Ema,
    EmaChain,
    Exp,
    Extremum,
    Lrelu,
    MathFunction,
    Negative,
    ReluMax,
    ReluMin,
    ReshuffleRows,
    Rounding,
    RoundingOp,
    SfpuModel,
    SfpuSpec,
    Signbit,
    Square,
    Typecast,
    UnaryFunction,
    UnaryMaxMin,
    ZeroComp,
    ZeroCompare,
    get_golden,
)
from helpers.golden_generators import UnarySFPUGolden, get_golden_generator
from helpers.llk_params import (
    ApproximationMode,
    DataCopyType,
    DestAccumulation,
    DestSync,
    MathOperation,
    PerfRunType,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import (
    QuasarSfpuVariant,
    flat_axes,
    generate_dest_depth_input_dimensions,
    generate_quasar_sfpu_format_variants,
    input_output_formats,
    parametrize,
    quasar_sfpu_dest_acc_modes,
    quasar_sfpu_fpu_route_variants,
    resolve_quasar_sfpu_variant,
    runtime,
    unique_quasar_sfpu_formats,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_dispatch_constants import (
    DROPOUT_PROBABILITY_MAX,
    DROPOUT_SCALE,
    DROPOUT_SEED,
    EMA_ALPHA_BITS,
    EMA_BETA_BITS,
    HARDSHRINK_LAMBDA,
    INT_MAXMIN_SCALAR,
    RELU_MAX_THRESHOLD,
    RELU_MIN_THRESHOLD,
    THRESHOLD_T,
    THRESHOLD_V,
    UNARY_BITWISE_SCALAR,
    UNARY_MAX_MIN_VALUE,
)
from helpers.sfpu_domains import (
    QUASAR_MAIN_UNARY_OPS,
    for_op,
    op_edge_points,
    sfpu_unary_ops,
)
from helpers.sfpu_op_types import op_types, op_types_templates, op_types_twin
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.target_config import TestTargetConfig
from helpers.test_config import (
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    APPROX_MODE,
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    INP_FLOAT32,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    SFPU_CLAMP_INT32_BOUNDS,
    SFPU_COMPUTE_API_KERNELS,
    SFPU_DROPOUT_PARAMS,
    SFPU_POWER_ITERATIVE_EXPONENT,
    SFPU_RELU_MAX_INT_THRESHOLD,
    SFPU_RELU_MIN_INT_THRESHOLD,
    SFPU_SOFTPLUS_PARAMS,
    SFPU_TEST_ITERATIONS,
    SFPU_UNARY_MAX_MIN_SCALAR,
    SFPU_UNARY_MAX_MIN_SIGN_MAGNITUDE,
    SFPU_UNARY_SIGN_MAGNITUDE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TYPECAST_FORMATS,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.ulp import ulp_distance, ulp_dtype
from helpers.utils import int32_to_smag32, passed_test, result_tensor


@pytest.fixture(autouse=True)
def _seed_rng():
    """Seed the RNG once per test so stimuli are deterministic across runs."""
    torch.manual_seed(42)


# Formats swept by every op.
SFPU_UNARY_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
    ]
)

# The trigonometry / inverse-hyperbolic transcendentals. Float-only (they share the
# SFPU_UNARY_FORMATS set), each with its own safe input domain (see prepare_trig_inputs).
TRIGONOMETRY_OPS = [
    MathOperation.Sin,
    MathOperation.Cos,
    MathOperation.Tan,
    MathOperation.Acosh,
    MathOperation.Asinh,
    MathOperation.Atanh,
    MathOperation.Atan,
    MathOperation.Asin,
    MathOperation.Acos,
]

INVERSE_TRIG_OPS = (MathOperation.Atan, MathOperation.Asin, MathOperation.Acos)

# The bound atan, asin and acos hold against the golden on top of the suite tolerance, relative,
# by output format: two fp32 steps, and one Float16_b step (the result is rounded to Float16_b once,
# from the fp32 body or by the packer).
INVERSE_TRIG_RTOL = {
    DataFormat.Float32: 2 * 2.0**-23,
    DataFormat.Float16_b: 2.0**-7,
}

# Two output steps, relative: the bound the tangent sweep holds on top of the suite tolerance.
TAN_RTOL = {
    DataFormat.Float32: 2 * 2.0**-23,
    DataFormat.Float16_b: 2 * 2.0**-7,
}

# Max |result - golden| for erf / erfc on [-3, 3], about two bf16 steps near 1; the suite's 0.05 is
# far looser. Float32 inputs build erf's fp32 table, as ttnn does, and are held to 2**-21. Float32
# erfc is held to 2**-12 (measured max 1.4e-4 at x = -1.403).
ERF_ERFC_ATOL = {
    (MathOperation.Erf, ApproximationMode.No, DataFormat.Float16_b): 2.0**-7,
    (MathOperation.Erf, ApproximationMode.No, DataFormat.Float32): 2.0**-7,
    (MathOperation.Erf, ApproximationMode.Yes, DataFormat.Float16_b): 2.0**-6,
    (MathOperation.Erf, ApproximationMode.Yes, DataFormat.Float32): 2.0**-6,
    (MathOperation.Erfc, ApproximationMode.No, DataFormat.Float16_b): 2.0**-6,
    (MathOperation.Erfc, ApproximationMode.No, DataFormat.Float32): 2.0**-12,
}
ERF_FP32_TABLE_ATOL = 2.0**-21


def _erf_fp32_table(mathop, formats):
    # ttnn defines INP_FLOAT32 for a float32 input, which selects erf's fp32 coefficient table.
    return mathop == MathOperation.Erf and formats.input_format == DataFormat.Float32


def _inp_float32(mathop, formats):
    # Digamma's fp32 table and its x >= 51.005 series also sit behind INP_FLOAT32.
    return _erf_fp32_table(mathop, formats) or (
        mathop == MathOperation.Digamma and formats.input_format == DataFormat.Float32
    )


# Digamma inputs either side of the fp32 table's 51.005 switch to the asymptotic series, past the
# bf16 table's x > 102 switch to the log series, and +inf (all but 1e5 exact in Float16_b).
# +NaN only in Float32: the Float16_b golden turns NaN into +inf.
DIGAMMA_SPECIAL_VALUES = (
    51.0,
    51.25,
    60.0,
    75.5,
    90.0,
    101.5,
    102.5,
    200.0,
    1000.0,
    1.0e5,
    math.inf,
)


def _digamma_special_values(torch_format) -> tuple:
    return DIGAMMA_SPECIAL_VALUES + (
        (math.nan,) if torch_format == torch.float32 else ()
    )


# The kernel's x > 102 switch from the rational to the log series.
DIGAMMA_SERIES_SWITCH = 102.0

# Relative bound on those inputs by output format and side of x = 102: two Float16_b steps; for
# Float32 the rational holds 2**-19 and the bf16 table's 3rd-order log polynomial 2**-11. With
# INP_FLOAT32 the series uses an fp32 log, so 2**-19 holds on both sides.
DIGAMMA_RTOL = {
    DataFormat.Float16_b: (2.0**-6, 2.0**-6),
    DataFormat.Float32: (2.0**-19, 2.0**-11),
}

# Largest Float16_b ULP error of digamma against the golden over the whole tile (measured 1 with one
# or two Newton steps on the bf16 table's reciprocal, 2 with none).
DIGAMMA_MAX_ULP = {DataFormat.Float16_b: 1}

# Largest Float16_b ULP error of erfinv against the golden over the whole tile, near-zero lanes included
# (measured 1).
ERFINV_MAX_ULP = {DataFormat.Float16_b: 1}


def _erf_erfc_atol(mathop, approx_mode, formats):
    if (
        _erf_fp32_table(mathop, formats)
        and approx_mode == ApproximationMode.No
        and formats.output_format == DataFormat.Float32
    ):
        return ERF_FP32_TABLE_ATOL
    return ERF_ERFC_ATOL[(mathop, approx_mode, formats.output_format)]


# Erf inputs around the |x| = 10 clamp, huge, infinite and ±0. NaN is left out (the simulators
# disagree on erf(NaN)), and so is the sign of zero (erf(-0) returns +0).
ERF_SPECIAL_VALUES = (
    0.0,
    -0.0,
    9.99,
    -9.99,
    10.0,
    -10.0,
    10.01,
    -10.01,
    1.0e5,
    -1.0e5,
    3.0e38,
    -3.0e38,
    math.inf,
    -math.inf,
)


# Erfc inputs on both sides of the |x| = 1.4 polynomial / exp split, in the exp tail and around the
# |x| = 5 clamp, huge, infinite and ±0 (all but 1e5 and 3e38 exact in Float16_b). NaN is left out,
# as for erf.
ERFC_SPECIAL_VALUES = (
    0.0,
    -0.0,
    1.3984375,
    -1.3984375,
    1.40625,
    -1.40625,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.96875,
    -4.96875,
    5.0,
    -5.0,
    5.03125,
    -5.03125,
    1.0e5,
    -1.0e5,
    3.0e38,
    -3.0e38,
    math.inf,
    -math.inf,
)

# The kernel's ERFC_SPLIT and ERFC_CLAMP: the exp tail covers |x| in (1.4, 5].
ERFC_SPLIT = 1.4
ERFC_CLAMP = 5.0
# Relative bounds on erfc in the exp tail, where erfc(x) < 0.05 hides the error from the absolute bound;
# measured max on ttsim: 0.031 for x <= 4, 0.158 at x = 5.
ERFC_TAIL_NEAR_END = 4.0
ERFC_TAIL_RTOL_NEAR = 0.04
ERFC_TAIL_RTOL = 0.17
# Float32 bound for |x| <= 1.4, the polynomial; measured max on ttsim 5.2e-5. A refit degree-7
# polynomial reaches 1.8e-4 there, under the global 2**-12 that the exp tail (1.4e-4) needs.
ERFC_POLY_ATOL_FP32 = 2.0**-13

ERF_ERFC_SPECIAL_VALUES = {
    MathOperation.Erf: ERF_SPECIAL_VALUES,
    MathOperation.Erfc: ERFC_SPECIAL_VALUES,
}


def _plant_erf_special_values(src_A: torch.Tensor, mathop) -> torch.Tensor:
    values = ERF_ERFC_SPECIAL_VALUES[mathop]
    flat = src_A.flatten().clone()
    flat[: len(values)] = torch.tensor(values, dtype=torch.float32).to(flat.dtype)
    return flat.view(src_A.shape)


# The six comparison-to-zero modes. These run integer formats too (and UInt16 via
# the Int16 container), so the sweep adds them to the float formats above.
COMP_OPS = [
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanZero,
    MathOperation.LessThanEqualZero,
    MathOperation.GreaterThanEqualZero,
]

# Ops that sweep the comp format set (float + integer formats) and build on the comp stimuli.
# Signbit is a pure sign-bit test: it differs from an IEEE `< 0` at -0.0 and negative NaN, and from
# Quasar's less_than_zero (a sign test that excludes -0 via v > neg_zero) only at -0.0. The
# comp stimuli seed +/-0.0 at a single datum and keep UInt16 below bit 15, so signbit adds its own
# per-face seeds on top of them (see prepare_signbit_inputs).
COMP_FORMAT_OPS = COMP_OPS + [MathOperation.Signbit]

RELU_CC_OPS = [
    MathOperation.Lrelu,
    MathOperation.ReluMin,
    MathOperation.ReluMax,
]

# Float rounding family. Domain [-10, 10] spans both signs so floor/ceil differ from trunc.
# Exact knees (round-half-to-even ties, integer boundaries) come from op_edge_points().
ROUNDING_OPS = [
    MathOperation.Floor,
    MathOperation.Ceil,
    MathOperation.Trunc,
    MathOperation.Frac,
    MathOperation.Round,
]

# Int32 only: Quasar has no UInt32 format, so the uint32 variants are not registered.
UNARY_MAX_MIN_FLOAT_OPS = [MathOperation.UnaryMax, MathOperation.UnaryMin]
UNARY_MAX_MIN_INT32_OPS = [MathOperation.UnaryMaxInt32, MathOperation.UnaryMinInt32]
UNARY_MAX_MIN_OPS = UNARY_MAX_MIN_FLOAT_OPS + UNARY_MAX_MIN_INT32_OPS

SFPU_INT32_FORMATS = input_output_formats([DataFormat.Int32], same=True)

# Extra (integer) formats only COMP_FORMAT_OPS (the comp family + signbit) sweep. Int32/Int16/Int8
# (signed) and UInt8 (unsigned) use their native Quasar dest format. UInt16 is the exception: it has no native Quasar
# dest format, so the inference routes its data path through Int16 and sets FormatConfig.sfpu_src=
# UInt16, the only stage the comp/signbit kernels read as uint16.
SFPU_COMP_EXTRA_FORMATS = input_output_formats(
    [
        DataFormat.Int32,
        DataFormat.Int16,
        DataFormat.Int8,
        DataFormat.UInt16,
        DataFormat.UInt8,
    ],
    same=True,
)


# ---------------------------------------------------------------------------
# Per-operation input preparation (folded verbatim from the standalone files)
# ---------------------------------------------------------------------------
def _log_uniform_signed_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    max_safe_value: float,
) -> torch.Tensor:
    """
    Shared input builder for abs/square.

    Produces a log-uniform magnitude distribution across orders of magnitude
    with random signs, clamped to ``max_safe_value`` and converted to
    ``input_format``. ``src_A`` seeds the magnitudes and ``src_B`` the signs;
    callers supply the op-specific ``max_safe_value`` ceiling.
    """
    input_torch_format = format_dict[input_format]
    input_finfo = torch.finfo(input_torch_format)

    min_magnitude = max(1e-6, input_finfo.tiny * 100)  # Avoid denormals

    # Ensure src_A and src_B don't contain inf/nan before normalization
    src_A_float = src_A.to(torch.float32)
    src_B_float = src_B.to(torch.float32)

    # Normalize src_A to [0, 1] range for log-uniform distribution
    src_A_min = src_A_float.min()
    src_A_max = src_A_float.max()
    src_A_normalized = (
        (src_A_float - src_A_min) / (src_A_max - src_A_min)
        if src_A_max > src_A_min
        else torch.zeros_like(src_A_float)
    )

    # Use log-uniform distribution for magnitudes to test across orders of magnitude
    log_min = torch.log(torch.tensor(min_magnitude, dtype=torch.float32))
    log_max = torch.log(torch.tensor(max_safe_value, dtype=torch.float32))
    magnitudes = torch.exp(log_min + src_A_normalized * (log_max - log_min))

    # Randomly assign signs to get both positive and negative values
    src_B_min = src_B_float.min()
    src_B_max = src_B_float.max()
    src_B_normalized = (
        (src_B_float - src_B_min) / (src_B_max - src_B_min)
        if src_B_max > src_B_min
        else torch.zeros_like(src_B_float)
    )
    signs = torch.where(src_B_normalized < 0.5, -1.0, 1.0)

    # Apply signs and clamp to safe range BEFORE converting to input format
    src_A_values = signs * magnitudes
    src_A_values = torch.clamp(src_A_values, -max_safe_value, max_safe_value)
    return src_A_values.to(input_torch_format)


def prepare_abs_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Prepare input tensor for absolute value operation with safe value ranges.

    Abs preserves magnitude, so values only need to fit in BOTH the input and
    output formats; the shared log-uniform builder handles the distribution.
    """
    input_torch_format = format_dict[input_format]
    input_finfo = torch.finfo(input_torch_format)
    output_finfo = torch.finfo(format_dict[output_format])

    # For abs, output magnitude equals input magnitude, so values must fit in
    # BOTH input and output formats.
    max_safe_value = min(input_finfo.max, output_finfo.max) * 0.9
    # Special handling for bfloat16: limit to reasonable bounds to avoid
    # precision issues at extreme values.
    if input_torch_format == torch.bfloat16:
        max_safe_value = min(max_safe_value, 1e4)
    else:
        max_safe_value = min(max_safe_value, input_finfo.max * 0.9)

    return _log_uniform_signed_inputs(src_A, src_B, input_format, max_safe_value)


def prepare_square_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Prepare input tensor for square operation with safe value ranges.

    For squaring, x² must fit in the OUTPUT format, so the magnitude ceiling is
    derived from sqrt(output_max); the shared log-uniform builder handles the
    distribution.
    """
    input_torch_format = format_dict[input_format]
    input_finfo = torch.finfo(input_torch_format)
    output_finfo = torch.finfo(format_dict[output_format])

    # For squaring, x² must fit in the OUTPUT format.
    max_safe_value = math.sqrt(output_finfo.max) * 0.9
    # Special handling for bfloat16: wide range but limited precision.
    if input_torch_format == torch.bfloat16:
        max_safe_value = min(max_safe_value, 1e4)  # 10000² = 1e8 fits comfortably
    else:
        # For Float16, ensure the input itself fits in the input format.
        max_safe_value = min(max_safe_value, math.sqrt(input_finfo.max) * 0.9)

    return _log_uniform_signed_inputs(src_A, src_B, input_format, max_safe_value)


LOG_OPS = (MathOperation.Log, MathOperation.LogWithBase, MathOperation.Log10)

# Log inputs outside the polynomial, planted on the first lanes; NaN-result ones only in Float32
# because the Float16_b golden turns NaN into +inf.
LOG_SPECIAL_VALUES = (
    0.0,
    -0.0,
    math.inf,
    2.0**-126,
    1.5 * 2.0**-126,
    1.75 * 2.0**-126,
    2.0**-125,
    1.0,
    2.0,
    0.5,
    2.0**100,
    2.0**-100,
    3.0e38,
)
LOG_NAN_VALUES = (-math.inf, math.nan, -1.0, -2.5, -(2.0**-126))


def _log_special_values(torch_format) -> tuple:
    return LOG_SPECIAL_VALUES + (
        LOG_NAN_VALUES if torch_format == torch.float32 else ()
    )


def _plant_log_special_values(src_A: torch.Tensor) -> torch.Tensor:
    values = _log_special_values(src_A.dtype)
    flat = src_A.flatten().clone()
    flat[: len(values)] = torch.tensor(values, dtype=torch.float32).to(flat.dtype)
    return flat.view(src_A.shape)


# Largest ULP error of accurate mish on [-20, 10] (measured 1 and 5). Without its Newton steps the
# reciprocal is the fast mode's, which is 2 ULP in bf16 and thousands in fp32.
MISH_ACCURATE_MAX_ULP = {DataFormat.Float16_b: 1, DataFormat.Float32: 8}


# Large negative inputs, where mish is 0; they reach accurate fp32's clamp of the exp argument.
def _mish_large_negatives(torch_format) -> tuple:
    return (-1.0e7, -1.7e7, -1.0e30, torch.finfo(torch_format).min)


def _plant_mish_large_negatives(src_A: torch.Tensor) -> torch.Tensor:
    values = _mish_large_negatives(src_A.dtype)
    flat = src_A.flatten().clone()
    flat[: len(values)] = torch.tensor(values, dtype=torch.float32).to(flat.dtype)
    return flat.view(src_A.shape)


# Largest ULP error of tanhshrink against the golden (measured 1 and 13 over every bf16 input and
# 65536 fp32 inputs).
TANHSHRINK_MAX_ULP = {DataFormat.Float16_b: 1, DataFormat.Float32: 13}

# Largest ULP error of cumprod against the golden (measured 1 and 6 over the sweep). The per-format tolerance
# alone passes a carry seeded one bf16 step off 1.0; that is thousands of fp32 ULP.
CUMPROD_MAX_ULP = {DataFormat.Float16_b: 1, DataFormat.Float32: 6}

# Tanhshrink inputs at the |x| = 1 path switch, around the fp32 clamp at |x| = 9, huge and infinite.
TANHSHRINK_SPECIAL_VALUES = (
    1.0,
    -1.0,
    9.0,
    -9.0,
    9.0625,
    -9.0625,
    1.0e5,
    -1.0e5,
    math.inf,
    -math.inf,
)

# Largest ULP error of fp32 softplus on [-80, 30] (measured 5).
SOFTPLUS_FP32_MAX_ULP = 16

# fp32 inputs at and past the kernel's 87.5 clamp, where exp(-|t|) is below the fp32 normal range: softplus is 0.
SOFTPLUS_FP32_FTZ_INPUTS = (-87.5, -100.0, -1000.0)


def _plant_tanhshrink_special_values(src_A: torch.Tensor) -> torch.Tensor:
    flat = src_A.flatten().clone()
    n = len(TANHSHRINK_SPECIAL_VALUES)
    flat[:n] = torch.tensor(TANHSHRINK_SPECIAL_VALUES, dtype=torch.float32).to(
        flat.dtype
    )
    return flat.view(src_A.shape)


def prepare_inputs_for_operation(
    src_A: torch.Tensor,
    mathop: MathOperation,
    input_format: DataFormat,
    output_format: DataFormat = None,
) -> torch.Tensor:
    """
    Prepare input tensor for the nonlinear ops (exp, gelu, relu, reciprocal,
    sqrt, rsqrt, tanh, sigmoid, silu) with operation-specific safe value ranges.
    """
    torch_format = format_dict[input_format]

    if mathop == MathOperation.Exp:
        # Scale to range [-10, 10] for exp - avoids overflow while testing meaningful range
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Hardmish:
        # for_op spans the piecewise region [-2, 0] and both linear sides.
        spec = for_op(mathop, input_format).spec_A
        src_A = spec.low + src_A.to(torch.float32) * (spec.high - spec.low)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Gelu:
        # Scale to range [-10, 10] for gelu - balanced negative/near-zero/positive coverage
        min_val = -10.0
        max_val = 10.0
        src_A = torch.empty_like(src_A, dtype=torch.float32).uniform_(min_val, max_val)
    elif mathop == MathOperation.Relu:
        # Scale to range including negative and positive values for ReLU testing
        finfo = torch.finfo(torch_format)
        min_val = finfo.min / 2  # Use half range to avoid extremes
        max_val = finfo.max / 2
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Lrelu:
        min_val = -5.0
        max_val = 5.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.ReluMin:
        min_val = -5.0
        max_val = 2.0 * RELU_MIN_THRESHOLD
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.ReluMax:
        min_val = -5.0
        max_val = 2.0 * RELU_MAX_THRESHOLD
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Sqrt:
        # Scale to positive range using log-uniform distribution.
        # CRITICAL: golden converts input -> output format FIRST, then computes sqrt,
        # so the input must fit in the output format when converted.
        finfo = torch.finfo(torch_format)
        min_val = max(1e-6, finfo.tiny * 100)
        if output_format:
            output_torch_format = format_dict[output_format]
            output_finfo = torch.finfo(output_torch_format)
            if output_torch_format in (torch.float16, torch.bfloat16):
                max_input_for_format = output_finfo.max  # Input must fit in output
                max_safe_sqrt = output_finfo.max * 0.95  # Leave 5% headroom
                max_input_for_sqrt = max_safe_sqrt**2  # Max input so sqrt fits
                max_val = min(finfo.max, max_input_for_format, max_input_for_sqrt)
                max_val = min(max_val, output_finfo.max * 0.8)  # extra safety
            else:
                max_val = finfo.max
        else:
            if torch_format in (torch.float16, torch.bfloat16):
                max_val = min(finfo.max, 1e4)  # sqrt(1e4) = 100, safe for 16-bit
            else:
                max_val = finfo.max  # Float32 can handle larger values
        # Transform uniform [0,1) to log-uniform [min_val, max_val]
        log_min = torch.log(torch.tensor(min_val, dtype=torch.float32))
        log_max = torch.log(torch.tensor(float(max_val), dtype=torch.float32))
        src_A_float32 = torch.exp(
            log_min + src_A.to(torch.float32) * (log_max - log_min)
        )
        src_A_float32 = torch.clamp(src_A_float32, min_val, max_val)

        # Final safety: ensure values fit in output format when converted
        if output_format and output_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        ):
            output_torch_format = format_dict[output_format]
            output_finfo = torch.finfo(output_torch_format)
            src_A_converted = src_A_float32.to(output_torch_format)
            if torch.any(torch.isinf(src_A_converted)):
                max_safe_input = output_finfo.max * 0.8
                src_A_float32 = torch.clamp(src_A_float32, min_val, max_safe_input)

        src_A = src_A_float32.to(torch_format)

        # After converting to input format, re-verify values still fit in output format
        if output_format and output_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        ):
            output_torch_format = format_dict[output_format]
            output_finfo = torch.finfo(output_torch_format)
            src_A_converted = src_A.to(output_torch_format)
            if torch.any(torch.isinf(src_A_converted)):
                max_safe_input = output_finfo.max * 0.75  # Very conservative
                src_A_float32 = src_A.to(torch.float32)
                src_A_float32 = torch.clamp(src_A_float32, min_val, max_safe_input)
                src_A = src_A_float32.to(torch_format)
    elif mathop == MathOperation.Reciprocal:
        # Scale to range avoiding zero to prevent division by zero
        finfo = torch.finfo(torch_format)
        min_val = max(1e-6, finfo.tiny * 100)
        max_val = finfo.max / 2  # Avoid very large values that might underflow
        log_min = torch.log(torch.tensor(min_val, dtype=torch.float32))
        log_max = torch.log(torch.tensor(float(max_val), dtype=torch.float32))
        src_A_float32 = torch.exp(
            log_min + src_A.to(torch.float32) * (log_max - log_min)
        )
        src_A_float32 = torch.where(
            torch.abs(src_A_float32) < min_val,
            torch.sign(src_A_float32) * min_val,
            src_A_float32,
        )
        src_A = src_A_float32.to(torch_format)
    elif mathop == MathOperation.Rsqrt or mathop in LOG_OPS:
        # Full representable range via log-uniform distribution
        # (rsqrt and log accept only positive inputs).
        finfo = torch.finfo(torch_format)
        min_val = max(1e-6, finfo.tiny * 100)
        max_val = finfo.max
        log_min = torch.log(torch.tensor(min_val, dtype=torch.float32))
        log_max = torch.log(torch.tensor(float(max_val), dtype=torch.float32))
        src_A = torch.exp(log_min + src_A.to(torch.float32) * (log_max - log_min)).to(
            torch_format
        )
        if mathop in LOG_OPS:
            src_A = _plant_log_special_values(src_A)
    elif mathop == MathOperation.Tanh:
        # Scale to range [-10, 10] for tanh
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Sigmoid:
        # Scale to range [-10, 10] for sigmoid
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Mish:
        # [-20, 10] covers both forms and the x >= 8 saturation.
        min_val = -20.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
        src_A = _plant_mish_large_negatives(src_A)
    elif mathop == MathOperation.Silu:
        # Scale to range [-10, 10] for SiLU (avoid overflow with negative exponential)
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop == MathOperation.Clamp:
        # Clamp bounds are fixed to [-1, 1]; span past both to exercise the lower/upper/pass-through
        # cases (mirrors sfpu_domains' Clamp spec).
        min_val = -2.0
        max_val = 2.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop in (MathOperation.Neg, MathOperation.Dropout):
        # Neg and dropout's p = 0 path (x * 2.0) are exact; span both signs.
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
    elif mathop in (
        MathOperation.Softplus,
        MathOperation.Softsign,
        MathOperation.I0,
        MathOperation.Erf,
        MathOperation.Erfc,
        MathOperation.Tanhshrink,
        MathOperation.Digamma,
    ):
        # for_op spans softplus' t < -5 tail and linear threshold, softsign's [-5, 5], i0's
        # |x| <= 3.75 fit, erf / erfc's [-3, 3], tanhshrink's [-5, 5] and digamma's [0.1, 50].
        spec = for_op(mathop, input_format).spec_A
        min_val = spec.low
        max_val = spec.high
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        src_A = src_A.to(torch_format)
        if mathop in ERF_ERFC_SPECIAL_VALUES:
            src_A = _plant_erf_special_values(src_A, mathop)
        if mathop == MathOperation.Tanhshrink:
            src_A = _plant_tanhshrink_special_values(src_A)
        if mathop == MathOperation.Softplus and output_format == DataFormat.Float32:
            flat = src_A.flatten().clone()
            flat[: len(SOFTPLUS_FP32_FTZ_INPUTS)] = torch.tensor(
                SOFTPLUS_FP32_FTZ_INPUTS, dtype=torch.float32
            ).to(flat.dtype)
            src_A = flat.view(src_A.shape)
        if mathop == MathOperation.Digamma:
            values = _digamma_special_values(src_A.dtype)
            flat = src_A.flatten().clone()
            flat[: len(values)] = torch.tensor(values, dtype=torch.float32).to(
                flat.dtype
            )
            src_A = flat.view(src_A.shape)
    elif mathop in ROUNDING_OPS:
        # [-10, 10] spans both signs so floor/ceil differ from trunc. Overlay op_edge_points()
        # so ties and integer knees are exact; a uniform draw does not hit them.
        min_val = -10.0
        max_val = 10.0
        src_A = min_val + src_A.to(torch.float32) * (max_val - min_val)
        edges = op_edge_points(mathop)
        if edges:
            flat = src_A.flatten()
            n = min(len(edges), flat.numel())
            flat[:n] = torch.tensor(edges[:n], dtype=flat.dtype)
            src_A = flat.view(src_A.shape)
        src_A = src_A.to(torch_format)
    # else: keep src_A as-is

    return src_A


def prepare_trig_inputs(
    src_A: torch.Tensor,
    mathop: MathOperation,
    input_format: DataFormat,
) -> torch.Tensor:
    """
    Map the uniform [0, 1] stimulus into each op's safe domain so the Quasar kernel
    stays in its accurate range:
      sin / cos — [-pi, pi] (argument reduction is valid far wider, but a small domain
                  keeps the Maclaurin polynomial precise).
      tan      — [-1.3, 1.3] (the sfpu_domains range, inside the poles at +-pi/2).
      asinh    — [-10, 10] (log polynomial stable away from overflow).
      acosh    — [1.1, 50]  (x >= 1 domain; avoid near-1 where the 3rd-order log loses
                  precision).
      atanh    — [-0.9, 0.9] (|x| < 1 domain with margin so RECIP does not blow up).
    """
    torch_format = format_dict[input_format]
    u = src_A.to(torch.float32)  # uniform [0, 1] from the uniform stimuli spec

    if mathop in (MathOperation.Sin, MathOperation.Cos):
        lo, hi = -math.pi, math.pi
    elif mathop in (MathOperation.Tan, *INVERSE_TRIG_OPS):
        spec = for_op(mathop, input_format).spec_A
        lo, hi = spec.low, spec.high
    elif mathop == MathOperation.Asinh:
        lo, hi = -10.0, 10.0
    elif mathop == MathOperation.Acosh:
        lo, hi = 1.1, 50.0
    elif mathop == MathOperation.Atanh:
        lo, hi = -0.9, 0.9
    else:
        return src_A

    return (lo + u * (hi - lo)).to(torch_format)


def prepare_cumsum_inputs(
    src_A: torch.Tensor,
    input_format: DataFormat,
) -> torch.Tensor:
    """
    Map the uniform [0, 1] stimulus into [-1, 1] for the column-wise cumulative sum.

    A column total chains up to 32 adds, so |x| <= 1 keeps every partial sum inside +-32 —
    well inside Float16's range, and clear of the subnormal magnitudes the SFPU MAD
    datapath flushes to zero. Both signs are covered so the chain sees cancellation as
    well as growth.
    """
    u = src_A.to(torch.float32)  # uniform [0, 1] from the uniform stimuli spec
    return (-1.0 + 2.0 * u).to(format_dict[input_format])


def prepare_cumprod_inputs(
    src_A: torch.Tensor,
    input_format: DataFormat,
) -> torch.Tensor:
    """
    Map the uniform [0, 1] stimulus onto +-[0.8, 1.2] for the column-wise cumulative product.

    A column product chains up to 32 multiplies, so |x| in [0.8, 1.2] keeps every partial
    product within [0.8**32, 1.2**32] ~ [8e-4, 3e2] - finite in Float16 and clear of the
    subnormal magnitudes the SFPU MAD datapath flushes to zero. The lower half of the
    stimulus is negated so the chain sees sign flips as well as growth and decay.
    """
    u = src_A.to(torch.float32)  # uniform [0, 1] from the uniform stimuli spec
    magnitude = 0.8 + 0.8 * (u % 0.5)
    return torch.where(u < 0.5, -magnitude, magnitude).to(format_dict[input_format])


def prepare_ema_inputs(
    src_A: torch.Tensor,
    input_format: DataFormat,
) -> torch.Tensor:
    """Map uniform [0, 1] to [-4, 4]; alpha + beta = 1 keeps every output in range."""
    u = src_A.to(torch.float32)
    return (-4.0 + 8.0 * u).to(format_dict[input_format])


# Ops whose result depends on where in the tile a datum sits, so L1 has to hold a real tilized tile.
# Every other op in this suite is element-wise and cannot tell a tilized buffer from a row-major one,
# which is why the suite has always written the latter.
LAYOUT_SENSITIVE_OPS = (MathOperation.Cumsum, MathOperation.Cumprod, MathOperation.Ema)

_INT32_SMAG_MAX = 2**31 - 1
# Must exceed every |scalar| so negative inputs straddle a negative scalar.
UNARY_MAX_MIN_INT32_SPAN = 5000
UNARY_MAX_MIN_FLOAT_SPAN = 4.0
# Width of the bands at both int32 extremes (the sampler weights a band by its integer count).
UNARY_MAX_MIN_INT32_EXTREME_BAND = 63


def unary_max_min_stimuli_spec(mathop: MathOperation, scalar) -> StimuliSpec:
    """Both-sign stimuli straddling *scalar*, plus exact ties or both int32 extremes."""
    if mathop in UNARY_MAX_MIN_INT32_OPS:
        span = UNARY_MAX_MIN_INT32_SPAN
        assert span > abs(
            scalar
        ), f"Int32 span {span} must exceed |scalar| {abs(scalar)}"
        band = UNARY_MAX_MIN_INT32_EXTREME_BAND
        return StimuliSpec.uniform(
            intervals=[
                (-span, span),
                (-_INT32_SMAG_MAX, -_INT32_SMAG_MAX + band),
                (_INT32_SMAG_MAX - band, _INT32_SMAG_MAX),
            ]
        )
    span = UNARY_MAX_MIN_FLOAT_SPAN
    assert span > abs(scalar), f"float span {span} must exceed |scalar| {abs(scalar)}"
    return StimuliSpec.uniform(intervals=[(-span, span), (scalar, scalar)])


def prepare_unary_inputs(
    mathop: MathOperation,
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """Dispatch to the op-specific input-preparation routine."""
    if mathop == MathOperation.Abs:
        return prepare_abs_inputs(src_A, src_B, input_format, output_format)
    if mathop == MathOperation.Square:
        return prepare_square_inputs(src_A, src_B, input_format, output_format)
    if mathop == MathOperation.Cumsum:
        return prepare_cumsum_inputs(src_A, input_format)
    if mathop == MathOperation.Cumprod:
        return prepare_cumprod_inputs(src_A, input_format)
    if mathop == MathOperation.Ema:
        return prepare_ema_inputs(src_A, input_format)
    if mathop in TRIGONOMETRY_OPS:
        return prepare_trig_inputs(src_A, mathop, input_format)
    if mathop == MathOperation.Signbit:
        return prepare_signbit_inputs(src_A, src_B, input_format, output_format)
    if mathop == MathOperation.Heaviside:
        return prepare_heaviside_inputs(src_A, src_B, input_format, output_format)
    if mathop in FLOAT_CLASS_PREDICATES:
        return prepare_float_class_inputs(src_A, src_B, input_format, output_format)
    if mathop in COMP_FORMAT_OPS:
        # Unsigned formats need non-negative stimuli (a signed split would wrap under the unsigned
        # dtype); signed formats use the sign-vs-magnitude builder.
        if input_format in (DataFormat.UInt16, DataFormat.UInt8):
            return prepare_comp_inputs_uint(src_A, src_B, input_format)
        return prepare_comp_inputs(src_A, src_B, input_format, output_format)
    return prepare_inputs_for_operation(src_A, mathop, input_format, output_format)


def prepare_comp_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Prepare input tensor for comparison-to-zero operations.

    Mixes positive, negative, exact +0.0/-0.0, and small-magnitude values so the
    sign-vs-magnitude split (ltz/gtz are sign tests; eqz/nez are magnitude tests)
    is exercised. Avoids NaN/subnormal stimuli, which SFPSETCC does not special-case
    and on which Quasar and an IEEE golden could disagree.
    """
    input_torch_format = format_dict[input_format]

    # Integer formats (Int32 / Int16, both signed): comparison-to-zero only depends on sign and
    # zero-ness, not magnitude. The default integer stimuli are non-negative, so split src_B about
    # its median to sign roughly half the lanes negative (spread across every face), then seed a few
    # exact zeros/extremes to exercise all six modes.
    if not input_torch_format.is_floating_point:
        big = torch.iinfo(input_torch_format).max // 8
        src_B_float = src_B.to(torch.float32)
        signs = torch.where(src_B_float < src_B_float.median(), -1, 1)
        values = (src_A.to(torch.int64) % big) * signs

        seeds = [0, 1, -1, big, -big, 2]
        flat = values.flatten()
        for i, seed in enumerate(seeds):
            if i < flat.numel():
                flat[i] = seed
        return flat.reshape(values.shape).to(input_torch_format)

    src_A_float = src_A.to(torch.float32)
    src_B_float = src_B.to(torch.float32)

    # Magnitudes in a comfortably-representable range, signed by src_B. src_B is non-negative under
    # the default spec, so split it about its median to sign roughly half the lanes negative.
    magnitudes = torch.clamp(torch.abs(src_A_float) * 0.5 + 0.5, 0.1, 100.0)
    signs = torch.where(src_B_float < src_B_float.median(), -1.0, 1.0)
    values = signs * magnitudes

    flat = values.flatten()
    # Seed exact zeros of both signs and a few small-magnitude values to pin
    # down the sign-vs-magnitude behaviour at the origin.
    if flat.numel() >= 8:
        flat[0] = 0.0  # +0.0
        flat[1] = -0.0  # -0.0
        flat[2] = 1.0
        flat[3] = -1.0
        flat[4] = 0.5
        flat[5] = -0.5
        flat[6] = 2.0
        flat[7] = -2.0
    values = flat.reshape(values.shape)

    return values.to(input_torch_format)


def prepare_comp_inputs_uint(
    src_A: torch.Tensor, src_B: torch.Tensor, input_format: DataFormat
) -> torch.Tensor:
    """
    Non-negative stimuli for an unsigned comp path (UInt8 / UInt16).

    UInt16 rides the Int16/SMAG16 container, so its values are kept in [0, 32767] where the bit
    pattern is identical read as signed or unsigned. UInt8 uses its native UINT8 dest, so it spans
    the full [0, 255] range (bit 7 set is exercised). Seeds exact zero and a couple of extremes so
    every comparison mode is hit; the signed and unsigned goldens coincide on non-negative inputs.
    """
    # Signed-safe magnitude ceiling: half-range for UInt16 (Int16 container), full range for UInt8.
    hi = 32767 if input_format == DataFormat.UInt16 else 255
    values = (src_A.to(torch.int64).abs() % (hi + 1)) | (
        src_B.to(torch.int64).abs() % 256
    )  # mix in low bits from B for variety, stays non-negative
    values = values % (hi + 1)

    flat = values.flatten()
    for i, seed in enumerate([0, 1, 2, hi, 100, 0]):
        if i < flat.numel():
            flat[i] = seed
    return flat.reshape(values.shape).to(format_dict[input_format])


# Raw bit patterns of a quiet NaN of either sign, per float input format, as (view dtype, +NaN,
# -NaN). Written through a signed integer view, so -NaN is the two's-complement spelling of
# 0xFFC00000 / 0xFFC0 / 0xFE00, and no float conversion can canonicalise the NaN's sign.
_SIGNED_NAN_BITS = {
    DataFormat.Float32: (torch.int32, 0x7FC00000, -0x00400000),
    DataFormat.Float16_b: (torch.int16, 0x7FC0, -0x0040),
    DataFormat.Float16: (torch.int16, 0x7E00, -0x0200),
}

# Elements per 16x16 face. The suite writes row-major data that the hardware reads as tiles, so
# every consecutive FACE_ELEMS-element chunk of the flat input lands in its own face.
FACE_ELEMS = MAX_FACE_R_DIM * FACE_C_DIM

# Where a run of planted edge patterns starts in its face: lane _EDGE_RUN_FIRST_LANE of the first
# row, then one row and one lane further in each following face.
_EDGE_RUN_FIRST_LANE = 8
_EDGE_RUN_FACE_STEP = FACE_C_DIM + 1


def _edge_run_start(base: int, face: int) -> int:
    """
    Flat index at which face *face*, whose first element is *base*, gets its run of edge patterns.

    The step repeats every four faces, which keeps the run inside its face for any tile count.
    """
    return base + _EDGE_RUN_FIRST_LANE + _EDGE_RUN_FACE_STEP * (face % 4)


def prepare_signbit_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Comp stimuli plus the inputs on which a sign-bit test differs from a compare.

    Floats: every face gets +0.0, -0.0, +NaN and -NaN, so a compare-based kernel (wrong at -0.0 and
    -NaN) or a datacopy that drops the sign of -0.0 fails in every face, not at one datum. UInt16: the
    comp builder stays below bit 15, so seed 0x8000 / 0xFFFF per face to catch a sign-extending load
    (signbit of an unsigned value is always 0). Other integer formats keep the comp stimuli, which
    already sign about half the lanes across every face.
    """
    if input_format in (DataFormat.UInt16, DataFormat.UInt8):
        values = prepare_comp_inputs_uint(src_A, src_B, input_format)
        if input_format == DataFormat.UInt16:
            flat = values.flatten()
            for base in range(0, flat.numel(), FACE_ELEMS):
                flat[base + 8] = 0x8000
                flat[base + 9] = 0xFFFF
            values = flat.reshape(values.shape)
        return values

    values = prepare_comp_inputs(src_A, src_B, input_format, output_format)
    if input_format not in _SIGNED_NAN_BITS:
        return values

    int_dtype, pos_nan, neg_nan = _SIGNED_NAN_BITS[input_format]
    flat = values.flatten().clone()
    bits = flat.view(int_dtype)
    for base in range(0, flat.numel(), FACE_ELEMS):
        flat[base + 8] = 0.0
        flat[base + 9] = -0.0
        bits[base + 10] = pos_nan
        bits[base + 11] = neg_nan
    return flat.reshape(values.shape)


def _drops_zero_and_nan_sign(mathop: MathOperation, variant: QuasarSfpuVariant) -> bool:
    """
    Whether this signbit route reaches Dest through Quasar's 32-bit-Dest FPU datacopy.

    That datacopy is ELWADD (SrcA + SrcB, SrcB zero; llk_math_eltwise_unary_datacopy.h), and the add
    returns +0.0 for -0.0 + 0.0 and a positive NaN for a negative one, so the sign bit of -0.0 and
    -NaN never reaches the SFPU. Measured on emu-quasar-1x3 for every Float16/Float16_b ELWADD route;
    the 16-bit-Dest MOVA2D route and Unpack-to-Dest keep both signs. Only signbit can see the
    difference (its result is the raw sign bit), so only signbit models it.
    """
    return (
        mathop == MathOperation.Signbit
        and variant.uses_fpu
        and variant.dest_acc == DestAccumulation.Yes
        and format_dict[variant.formats.input_format].is_floating_point
    )


def _elwadd_datacopy_dest_image(src: torch.Tensor) -> torch.Tensor:
    """
    Signbit golden input for an ELWADD route: -0.0 and every NaN reach the SFPU sign-clear.

    Both are spelled +0.0, which has the same sign bit as the positive NaN the datacopy really leaves
    in Dest: the golden's bf16-input / 32-bit-Dest path re-canonicalises a positive NaN to a negative
    one (torch's fp32 -> bf16 cast), which would put the sign bit back.
    """
    return torch.where((src == 0) | torch.isnan(src), torch.zeros_like(src), src)


# Heaviside edge inputs as raw bits, per float input format: (signed view dtype, bit width, patterns).
# Both zeros, the smallest and largest denormal and the smallest normal of either sign, both
# infinities, a quiet NaN of either sign, the largest finite of either sign, and +/-1.0.
_HEAVISIDE_EDGE_BITS = {
    DataFormat.Float32: (
        torch.int32,
        32,
        (
            0x00000000,
            0x80000000,
            0x00000001,
            0x80000001,
            0x007FFFFF,
            0x807FFFFF,
            0x00800000,
            0x80800000,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0xFFC00000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x3F800000,
            0xBF800000,
        ),
    ),
    DataFormat.Float16_b: (
        torch.int16,
        16,
        (
            0x0000,
            0x8000,
            0x0001,
            0x8001,
            0x007F,
            0x807F,
            0x0080,
            0x8080,
            0x7F80,
            0xFF80,
            0x7FC0,
            0xFFC0,
            0x7F7F,
            0xFF7F,
            0x3F80,
            0xBF80,
        ),
    ),
}
# The value calculate_heaviside returns at zero in the tt-llk harness (sfpu_operations_quasar.h).
HEAVISIDE_VALUE_AT_ZERO = 0.5


def prepare_heaviside_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Comp stimuli (finite values of both signs) with the edge patterns planted in every face.

    The run of patterns starts one row and one lane later in each face of a tile, so across a tile
    every pattern lands in different lanes and in both rows of an SFPU pass. The offset repeats every
    four faces, which keeps the run inside its face for any tile count.
    """
    values = prepare_comp_inputs(src_A, src_B, input_format, output_format)
    int_dtype, width, patterns = _HEAVISIDE_EDGE_BITS[input_format]
    flat = values.flatten().clone()
    bits = flat.view(int_dtype)
    for face, base in enumerate(range(0, flat.numel(), FACE_ELEMS)):
        for i, pattern in enumerate(patterns):
            # Two's-complement spelling, so the write goes through the signed integer view.
            signed = pattern - (1 << width) if pattern >> (width - 1) else pattern
            bits[_edge_run_start(base, face) + i] = signed
    return flat.reshape(values.shape)


def heaviside_expected(src: torch.Tensor, variant: QuasarSfpuVariant) -> torch.Tensor:
    """
    calculate_heaviside on the bits that reach the SFPU: the value at either zero, else 0.0 for a
    set sign bit and 1.0 for a clear one. Infinities, denormals and NaN dispatch on the sign bit like
    any other non-zero.

    Unpack-to-Dest delivers the input bits unchanged. The 32-bit-Dest FPU datacopy is an ELWADD (see
    _drops_zero_and_nan_sign): it clears the sign of -0.0 and of a negative NaN, and ttsim also has it
    flush a denormal to zero, so there a denormal takes the value at zero and every NaN is 1.0.
    """
    int_dtype, width, _ = _HEAVISIDE_EDGE_BITS[variant.formats.input_format]
    flat = src.flatten().contiguous()
    bits = flat.view(int_dtype).to(torch.int64)
    sign_set = bits < 0
    magnitude = bits & ((1 << (width - 1)) - 1)
    is_zero = magnitude == 0
    if variant.uses_fpu:
        is_denormal = flat.to(torch.float32).abs() < torch.finfo(torch.float32).tiny
        is_zero = is_zero | is_denormal
        sign_set = sign_set & ~torch.isnan(flat)
    expected = torch.where(sign_set, 0.0, 1.0)
    expected = torch.where(is_zero, HEAVISIDE_VALUE_AT_ZERO, expected)
    return expected.to(format_dict[variant.formats.output_format])


# isinf / isposinf / isneginf / isnan / isfinite and the torch predicate each one must equal.
FLOAT_CLASS_PREDICATES = {
    MathOperation.Isinf: torch.isinf,
    MathOperation.Isposinf: torch.isposinf,
    MathOperation.Isneginf: torch.isneginf,
    MathOperation.Isnan: torch.isnan,
    MathOperation.Isfinite: torch.isfinite,
}

# Raw bits on either side of every bound the predicates compare against, per float input format:
# (signed view dtype, bit width, patterns). Both infinities, the largest finite, the smallest and
# largest NaN payload and a quiet NaN of either sign, then ordinary values: both zeros, the smallest
# normal and +/-1.0.
_FLOAT_CLASS_EDGE_BITS = {
    DataFormat.Float32: (
        torch.int32,
        32,
        (
            0x7F800000,
            0xFF800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x7F800001,
            0xFF800001,
            0x7FFFFFFF,
            0xFFFFFFFF,
            0x7FC00000,
            0xFFC00000,
            0x00000000,
            0x80000000,
            0x00800000,
            0x80800000,
            0x3F800000,
            0xBF800000,
        ),
    ),
    DataFormat.Float16_b: (
        torch.int16,
        16,
        (
            0x7F80,
            0xFF80,
            0x7F7F,
            0xFF7F,
            0x7F81,
            0xFF81,
            0x7FFF,
            0xFFFF,
            0x7FC0,
            0xFFC0,
            0x0000,
            0x8000,
            0x0080,
            0x8080,
            0x3F80,
            0xBF80,
        ),
    ),
}
# One SFPU pass covers two 16-lane Dest rows; this is the pass of each face that is filled with
# non-finite values only.
_FLOAT_CLASS_NON_FINITE_PASS = 5
_SFPU_PASS_ELEMS = 2 * FACE_C_DIM


def _write_raw_bits(bits: torch.Tensor, start: int, patterns, width: int) -> None:
    """Write unsigned bit patterns through a signed integer view, from *start* on."""
    for i, pattern in enumerate(patterns):
        bits[start + i] = pattern - (1 << width) if pattern >> (width - 1) else pattern


def prepare_float_class_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Comp stimuli (finite values of both signs) with the bound patterns planted in every face.

    As in prepare_heaviside_inputs, the run of patterns moves one row and one lane per face. Every
    face also gets one SFPU pass of non-finite values only: with the finite passes around it, each
    predicate sees passes in which no lane matches, so a Dest step that depended on the predicated
    store writing a lane would misplace every later row.
    """
    values = prepare_comp_inputs(src_A, src_B, input_format, output_format)
    int_dtype, width, patterns = _FLOAT_CLASS_EDGE_BITS[input_format]
    non_finite = [
        p for p in patterns if (p & (0xFF << (width - 9))) == 0xFF << (width - 9)
    ]
    flat = values.flatten().clone()
    bits = flat.view(int_dtype)
    for face, base in enumerate(range(0, flat.numel(), FACE_ELEMS)):
        _write_raw_bits(bits, _edge_run_start(base, face), patterns, width)
        pass_start = base + _FLOAT_CLASS_NON_FINITE_PASS * _SFPU_PASS_ELEMS
        _write_raw_bits(bits, pass_start, (non_finite * 4)[:_SFPU_PASS_ELEMS], width)
    return flat.reshape(values.shape)


def float_class_expected(
    mathop: MathOperation, src: torch.Tensor, output_format: DataFormat
) -> torch.Tensor:
    """
    1.0 where the predicate holds and 0.0 elsewhere.

    The class of a value is the same on every route of float_edge_variants: Unpack-to-Dest delivers
    the input bits, and the ELWADD datacopy changes only the sign of a zero or a NaN and a denormal's
    magnitude.
    """
    holds = FLOAT_CLASS_PREDICATES[mathop](src.flatten().to(torch.float32))
    return torch.where(holds, 1.0, 0.0).to(format_dict[output_format])


def _edge_patterns(*tables) -> tuple:
    """The patterns of several edge tables as one run, each pattern once, in first-seen order."""
    return tuple(dict.fromkeys(pattern for table in tables for pattern in table))


# Comparison-to-zero edge inputs as raw bits, per float input format: (signed view dtype, bit width,
# patterns). The heaviside and float-class runs together.
_ZERO_COMP_EDGE_BITS = {
    fmt: (
        _HEAVISIDE_EDGE_BITS[fmt][0],
        _HEAVISIDE_EDGE_BITS[fmt][1],
        _edge_patterns(_HEAVISIDE_EDGE_BITS[fmt][2], _FLOAT_CLASS_EDGE_BITS[fmt][2]),
    )
    for fmt in _HEAVISIDE_EDGE_BITS
}


def prepare_zero_comp_edge_inputs(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    input_format: DataFormat,
    output_format: DataFormat,
) -> torch.Tensor:
    """
    Comp stimuli (finite values of both signs) with the edge patterns planted in every face.

    As in prepare_heaviside_inputs, the run of patterns moves one row and one lane per face.
    """
    values = prepare_comp_inputs(src_A, src_B, input_format, output_format)
    int_dtype, width, patterns = _ZERO_COMP_EDGE_BITS[input_format]
    flat = values.flatten().clone()
    bits = flat.view(int_dtype)
    for face, base in enumerate(range(0, flat.numel(), FACE_ELEMS)):
        _write_raw_bits(bits, _edge_run_start(base, face), patterns, width)
    return flat.reshape(values.shape)


def zero_comp_expected(
    mathop: MathOperation, src: torch.Tensor, variant: QuasarSfpuVariant
) -> torch.Tensor:
    """calculate_zero_comp on the bits that reach the SFPU: 1.0 where the comparison holds, else 0.0.

    A NaN is signed like any other element: that is what the kernel does today, not a contract;
    tt-metal#55273 tracks returning 0 for it, and its fix changes the NaN lanes here.
    """
    int_dtype, width, _ = _ZERO_COMP_EDGE_BITS[variant.formats.input_format]
    flat = src.flatten().contiguous()
    bits = flat.view(int_dtype).to(torch.int64)
    sign_set = bits < 0
    is_zero = (bits & ((1 << (width - 1)) - 1)) == 0
    if variant.uses_fpu:
        # The 32-bit-Dest FPU datacopy is an ELWADD (see _drops_zero_and_nan_sign).
        is_denormal = flat.to(torch.float32).abs() < torch.finfo(torch.float32).tiny
        is_zero = is_zero | is_denormal
        sign_set = sign_set & ~torch.isnan(flat)
    negative = sign_set & ~is_zero
    positive = ~sign_set & ~is_zero
    holds = {
        MathOperation.EqualZero: is_zero,
        MathOperation.NotEqualZero: ~is_zero,
        MathOperation.LessThanZero: negative,
        MathOperation.GreaterThanZero: positive,
        MathOperation.LessThanEqualZero: ~positive,
        MathOperation.GreaterThanEqualZero: ~negative,
    }[mathop]
    return torch.where(holds, 1.0, 0.0).to(format_dict[variant.formats.output_format])


# Inverse-trig edge inputs as raw bits of the positive value, per float input format: (signed view
# dtype, bit width, patterns); each is planted with either sign. Zero, the smallest normal, the
# asin/acos reduction cutoff 0.5625 and the values either side of it, 1.0 (the end of the asin/acos
# domain and the atan reduction boundary) and the values either side of it, 2.0, 2**26 (above
# which atan skips its reciprocal) and the value below it, the largest finite, infinity and a quiet NaN.
_INVERSE_TRIG_EDGE_BITS = {
    DataFormat.Float32: (
        torch.int32,
        32,
        (
            0x00000000,
            0x00800000,
            0x3F0FFFFF,
            0x3F100000,
            0x3F100001,
            0x3F7FFFFF,
            0x3F800000,
            0x3F800001,
            0x40000000,
            0x4C7FFFFF,
            0x4C800000,
            0x7F7FFFFF,
            0x7F800000,
            0x7FC00000,
        ),
    ),
    DataFormat.Float16_b: (
        torch.int16,
        16,
        (
            0x0000,
            0x0080,
            0x3F0F,
            0x3F10,
            0x3F11,
            0x3F7F,
            0x3F80,
            0x3F81,
            0x4000,
            0x4C7F,
            0x4C80,
            0x7F7F,
            0x7F80,
            0x7FC0,
        ),
    ),
}


def _edge_grid_inputs(
    src_A: torch.Tensor,
    low: float,
    high: float,
    input_format: DataFormat,
    edge_bits: dict,
) -> torch.Tensor:
    """An even grid from low to high with the edge patterns of both signs planted in every face."""
    int_dtype, width, patterns = edge_bits[input_format]
    flat = (
        torch.linspace(low, high, src_A.numel(), dtype=torch.float64)
        .to(format_dict[input_format])
        .contiguous()
    )
    bits = flat.view(int_dtype)
    sign_bit = 1 << (width - 1)
    signed_patterns = [p | sign for p in patterns for sign in (0, sign_bit)]
    for face, base in enumerate(range(0, flat.numel(), FACE_ELEMS)):
        _write_raw_bits(bits, _edge_run_start(base, face), signed_patterns, width)
    return flat.reshape(src_A.shape)


def prepare_inverse_trig_edge_inputs(
    src_A: torch.Tensor, mathop: MathOperation, input_format: DataFormat
) -> torch.Tensor:
    """
    An even grid over the op's sfpu_domains range with the edge patterns planted in every face.

    The grid replaces the uniform draw, which for Float16_b holds only 256 distinct values. As in
    prepare_heaviside_inputs, the run of patterns moves one row and one lane per face.
    """
    spec = for_op(mathop, input_format).spec_A
    return _edge_grid_inputs(
        src_A, spec.low, spec.high, input_format, _INVERSE_TRIG_EDGE_BITS
    )


# Sigmoid / silu edge inputs, as bit patterns planted in every face with both signs: zero, the
# smallest normal, 1.0, the exp overflow neighbourhood (88, 100), the largest finite, infinity and
# a quiet NaN. The NaN of either sign is the probe for a negate that is not a plain sign flip.
_SIGMOID_EDGE_BITS = {
    DataFormat.Float32: (
        torch.int32,
        32,
        (
            0x00000000,
            0x00800000,
            0x3F800000,
            0x42B00000,
            0x42C80000,
            0x7F7FFFFF,
            0x7F800000,
            0x7FC00000,
        ),
    ),
    DataFormat.Float16_b: (
        torch.int16,
        16,
        (0x0000, 0x0080, 0x3F80, 0x42B0, 0x42C8, 0x7F7F, 0x7F80, 0x7FC0),
    ),
}


SIGMOID_EDGE_GRID_RANGE = 10.0

# The kernels are built with SFPLOADMACRO unless TT_METAL_DISABLE_SFPLOADMACRO=1 (what TestConfig turns into
# -DDISABLE_SFPLOADMACRO); ttsim has no SFPLOADMACRO, so its CI runs the plain-SFPI build.
SFPLOADMACRO_ENABLED = os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO") != "1"


def prepare_sigmoid_edge_inputs(
    src_A: torch.Tensor, input_format: DataFormat
) -> torch.Tensor:
    """An even grid over +-SIGMOID_EDGE_GRID_RANGE with the edge patterns planted in every face."""
    return _edge_grid_inputs(
        src_A,
        -SIGMOID_EDGE_GRID_RANGE,
        SIGMOID_EDGE_GRID_RANGE,
        input_format,
        _SIGMOID_EDGE_BITS,
    )


# Bound on the finite lanes: sigmoid is off by up to 0.0051 at 0 (the reciprocal is approximate);
# silu by about 0.5 % of its value, plus one Float16_b step.
SIGMOID_EDGE_ATOL = 2.0**-7
SIGMOID_EDGE_RTOL = 2.0**-6


def sigmoid_edge_expected(mathop: MathOperation, src: torch.Tensor) -> torch.Tensor:
    """The fp64 reference on the input values, not rounded to the output format."""
    x = src.flatten().to(torch.float64)
    sigmoid = torch.sigmoid(x)
    return sigmoid if mathop == MathOperation.Sigmoid else x * sigmoid


def assert_sigmoid_edge_result(
    mathop: MathOperation,
    src: torch.Tensor,
    res_tensor: torch.Tensor,
    golden_tensor: torch.Tensor,
    variant: QuasarSfpuVariant,
) -> None:
    """
    Every lane within SIGMOID_EDGE_ATOL / SIGMOID_EDGE_RTOL of the fp64 reference, and the lanes the
    reference has no value for as below. The sign of a zero result is not checked: silu multiplies through
    SFPMUL, a MAD whose addend is +0.0, so silu(-0.0) can come back as +0.0.

    Silu of -inf and of a NaN is NaN (-inf times a zero sigmoid). Sigmoid of a NaN is NaN when SFPLOADMACRO
    is enabled: the macro negates through SFPMAD (-1*x+0), which keeps the NaN whatever its sign, and a NaN
    in gives a NaN out (tt-metal#68867). With DISABLE_SFPLOADMACRO the kernel negates with an SFPMOV sign
    flip, and a negated positive NaN turns the exponential path into a finite saturation: a NaN with the
    sign bit set returns NaN and one with it clear returns 1.0; the check keeps that model for those
    builds. In that build the sign the datacopy leaves in Dest decides which: the 32-bit-Dest FPU datacopy
    (ELWADD) clears the sign of a negative NaN.
    """
    res = res_tensor.flatten().to(torch.float64)
    ref = golden_tensor.flatten()
    x = src.flatten()
    in_dtype = _SIGMOID_EDGE_BITS[variant.formats.input_format][0]
    nan = torch.isnan(x)
    nan_negative = nan & (x.contiguous().view(in_dtype) < 0)
    if variant.uses_fpu and variant.dest_acc == DestAccumulation.Yes:
        nan_negative = torch.zeros_like(nan_negative)
    # The SFPMAD negate keeps a NaN of either sign: with SFPLOADMACRO every NaN lane returns NaN.
    # The op types (op_types_twin) negate with the sign flip in every build.
    macro_negate = SFPLOADMACRO_ENABLED and not op_types_templates()
    nan_expects_nan = nan if macro_negate else nan_negative

    ref_nan = torch.isnan(ref)
    close = torch.isclose(res, ref, rtol=SIGMOID_EDGE_RTOL, atol=SIGMOID_EDGE_ATOL)
    # The pack rounds FLT_MAX to +inf in Float16_b, so the packed reference is accepted too.
    ref_packed = ref.to(format_dict[variant.formats.output_format]).to(torch.float64)
    close |= torch.isclose(
        res, ref_packed, rtol=SIGMOID_EDGE_RTOL, atol=SIGMOID_EDGE_ATOL
    )
    if mathop == MathOperation.Sigmoid:
        close_to_one = torch.isclose(
            res, torch.ones_like(res), rtol=0.0, atol=SIGMOID_EDGE_ATOL
        )
        ok_nan = torch.where(nan_expects_nan, torch.isnan(res), close_to_one)
        ok = torch.where(nan, ok_nan, close)
    else:
        ok = torch.where(ref_nan, torch.isnan(res), close)
    bad = ~ok
    assert not bool(bad.any()), (
        f"{mathop.name} differs from its model in {int(bad.sum())} lanes, "
        f"{int((bad & nan).sum())} of them NaN inputs ({int((bad & nan_expects_nan).sum())} expected to return NaN)"
    )


_INVERSE_TRIG_REFERENCE = {
    MathOperation.Atan: torch.atan,
    MathOperation.Asin: torch.asin,
    MathOperation.Acos: torch.acos,
}


def inverse_trig_expected(
    mathop: MathOperation, src: torch.Tensor, output_format: DataFormat
) -> torch.Tensor:
    """
    The fp64 reference on the input values, rounded once to the output format.

    Stands in for UnarySFPUGolden on the edge stimulus, where that golden models the Wormhole and
    Blackhole store of a NaN (an infinity) for a 16-bit output.
    """
    reference = _INVERSE_TRIG_REFERENCE[mathop](src.flatten().to(torch.float64))
    return reference.to(format_dict[output_format])


def assert_inverse_trig_result(
    mathop: MathOperation,
    src: torch.Tensor,
    res_tensor: torch.Tensor,
    golden_tensor: torch.Tensor,
    variant: QuasarSfpuVariant,
) -> None:
    """
    Every lane within INVERSE_TRIG_RTOL of the golden, and the special lanes as below.

    The bound is relative with no absolute floor, so a golden of zero (asin and atan at either zero,
    acos at 1.0) only passes a zero. Where the golden is NaN (a NaN input, asin and acos outside
    [-1, 1]) a 32-bit output must be NaN; a 16-bit output must be non-finite, since a narrowing
    store may spell a NaN as an infinity. The sign of a NaN result is not checked: the result
    reader builds Float16_b tensors through a float conversion that drops it. A zero result
    carries the input's sign bit on the Unpack-to-Dest routes; the 32-bit-Dest FPU datacopy
    clears the sign of -0.0 before the SFPU (see _drops_zero_and_nan_sign).
    """
    output_format = variant.formats.output_format
    out_dtype = _INVERSE_TRIG_EDGE_BITS[output_format][0]
    in_dtype = _INVERSE_TRIG_EDGE_BITS[variant.formats.input_format][0]
    res = res_tensor.flatten().contiguous()
    golden = golden_tensor.flatten()
    golden_nan = torch.isnan(golden)

    res_non_finite = (
        torch.isnan(res)
        if output_format == DataFormat.Float32
        else ~torch.isfinite(res)
    )
    assert torch.all(
        res_non_finite[golden_nan]
    ), f"{mathop.name} is finite in {int((~res_non_finite[golden_nan]).sum())} lanes whose golden is NaN"

    close = torch.isclose(
        res.to(torch.float64),
        golden.to(torch.float64),
        rtol=INVERSE_TRIG_RTOL[output_format],
        atol=0.0,
    )
    assert torch.all(
        close | golden_nan
    ), f"{mathop.name} is outside its bound in {int((~(close | golden_nan)).sum())} lanes"

    if not variant.uses_fpu:
        zero = (golden == 0) & (src.flatten() == 0)
        res_negative = res.view(out_dtype) < 0
        src_negative = src.flatten().contiguous().view(in_dtype) < 0
        assert torch.equal(
            res_negative[zero], src_negative[zero]
        ), f"{mathop.name} lost the sign of a zero"


# ---------------------------------------------------------------------------
# Typecast: a *conversion* op whose applicability is per (src, dst) format pair,
# not per single format, so it cannot register in the generic unary-SFPU format
# matrix above. It is folded in here as a Typecast-aware OpConfig that carries its
# own pair sweep (TYPECAST_CASES) and input builder.
#
# The full reference matrix of SFPU arithmetic casts is swept (both directions of
# every reference-list pair), excluding two families: block-float (Bfp8_b / Bfp4_b),
# which are a pure unpack/pack gasket datacopy — not an SFPU op — and UInt32, which
# Quasar's DataFormat enum does not define. Each cast is one of:
#   float<->float : widen (store) or RNE narrow to fp16 (round-nearest-even)
#   float<->int32 : SFPCAST above 32768, int16 SFP_STOCH_RND below it
#   float->narrow int : ReLU for unsigned, then one SFP_STOCH_RND (full-float RNE, saturates)
#   int->float : SFPCAST (+ fp16 narrow if the dst is fp16)
#   int<->int : store sfpmem mode (widen/equal) or RNE narrow to 8-bit
#
# Int16 (signed 16-bit) is not in the ttnn typecast matrix, but the kernel handles
# it on every path (float->int16 is one SFP_STOCH_RND, int16<->int via the int->int
# path), so it is swept here too. Mirrors the UInt16 set; Int16 has a native Quasar
# dest format.
#
# Int8 is swept with Int8 circular buffers, not the UInt8-declared ones WH/BH needs:
# Quasar's Int8 is a native dest format whose datums are sign-magnitude, which is
# exactly what the kernel's SM8 load and store decode. Sign-magnitude has no -128, so
# the stimuli stay inside [-127, 127] (see _prepare_typecast_input). In a 32-bit Dest the datum
# is a whole word packed as Int32 instead (see _resolve_quasar_typecast_variant).
#
# The functor `calculate_typecast<IN_FMT, OUT_FMT, EN_32BIT_DEST>` needs the format pair at
# COMPILE time, but the unified dispatcher only carries `SfpuType` at compile time
# and formats at runtime. We bridge that with the `TYPECAST_FORMATS` template param,
# which bakes the pair as `constexpr DataFormat TYPECAST_IN_FORMAT / TYPECAST_OUT_FORMAT`
# per build variant.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TypecastCase:
    src: DataFormat
    dst: DataFormat


TYPECAST_CASES = (
    # float <-> float: widen on store, RNE narrow to fp16
    TypecastCase(DataFormat.Float16_b, DataFormat.Float32),
    TypecastCase(DataFormat.Float32, DataFormat.Float16_b),
    # float <-> int32: SFPCAST above 32768, int16 convert below it (+ fp16 narrow on the way back)
    TypecastCase(DataFormat.Float16_b, DataFormat.Int32),
    TypecastCase(DataFormat.Int32, DataFormat.Float16_b),
    TypecastCase(DataFormat.Float32, DataFormat.Int32),
    TypecastCase(DataFormat.Int32, DataFormat.Float32),
    # float <-> int16
    TypecastCase(DataFormat.Float16_b, DataFormat.Int16),
    TypecastCase(DataFormat.Int16, DataFormat.Float16_b),
    TypecastCase(DataFormat.Float32, DataFormat.Int16),
    TypecastCase(DataFormat.Int16, DataFormat.Float32),
    # float <-> uint16
    TypecastCase(DataFormat.Float16_b, DataFormat.UInt16),
    TypecastCase(DataFormat.UInt16, DataFormat.Float16_b),
    TypecastCase(DataFormat.Float32, DataFormat.UInt16),
    TypecastCase(DataFormat.UInt16, DataFormat.Float32),
    # float <-> uint8: clamps negatives, then RNE narrows
    TypecastCase(DataFormat.Float16_b, DataFormat.UInt8),
    TypecastCase(DataFormat.UInt8, DataFormat.Float16_b),
    TypecastCase(DataFormat.Float32, DataFormat.UInt8),
    TypecastCase(DataFormat.UInt8, DataFormat.Float32),
    # float <-> int8: signed RNE narrow, saturating to [-127, 127]
    TypecastCase(DataFormat.Float16_b, DataFormat.Int8),
    TypecastCase(DataFormat.Int8, DataFormat.Float16_b),
    TypecastCase(DataFormat.Float32, DataFormat.Int8),
    TypecastCase(DataFormat.Int8, DataFormat.Float32),
    # int <-> int: store sfpmem mode (widen/equal) or RNE narrow to 8-bit
    TypecastCase(DataFormat.UInt16, DataFormat.Int32),
    TypecastCase(DataFormat.Int32, DataFormat.UInt16),
    TypecastCase(DataFormat.UInt16, DataFormat.UInt8),
    TypecastCase(DataFormat.UInt8, DataFormat.UInt16),
    TypecastCase(DataFormat.Int16, DataFormat.Int32),
    TypecastCase(DataFormat.Int32, DataFormat.Int16),
    TypecastCase(DataFormat.Int16, DataFormat.UInt8),
    TypecastCase(DataFormat.UInt8, DataFormat.Int16),
    TypecastCase(DataFormat.Int8, DataFormat.Int32),
    TypecastCase(DataFormat.Int32, DataFormat.Int8),
    TypecastCase(DataFormat.Int8, DataFormat.Int16),
    TypecastCase(DataFormat.Int16, DataFormat.Int8),
    # Int8 <-> UInt8 plants values outside [0, 127]. See _INT8_TO_UINT8_SEEDS and _UINT8_TO_INT8_SEEDS.
    TypecastCase(DataFormat.Int8, DataFormat.UInt8),
    TypecastCase(DataFormat.UInt8, DataFormat.Int8),
)

_RANGE_SAFETY_FACTOR = 0.9

# Integers around the bf16 ulp=2 boundary (256). 255/256/258 are exact; 257 and 259
# are halfway cases that round-nearest-even must resolve (257→256, 259→260).
_INT32_TO_FP16B_RNE_BOUNDARIES = (255, 256, 257, 258, 259)


def _is_int32_to_fp16b(src_format: DataFormat, dst_format: DataFormat) -> bool:
    return src_format == DataFormat.Int32 and dst_format == DataFormat.Float16_b


def _is_uint16_to_fp32(src_format: DataFormat, dst_format: DataFormat) -> bool:
    return src_format == DataFormat.UInt16 and dst_format == DataFormat.Float32


# 32768 and 65535 catch a signed load: Quasar's signed 16-bit format is sign-magnitude,
# so a signed read gives -0.0 and -32767 instead.
_UINT16_TO_FP32_SEEDS = (0, 1, 32767, 32768, 65535)

# Signed -> unsigned clamps negatives to 0. UInt8 -> Int8 saturates to [-127, 127].
# Int32/Int16 -> Int8 plants values the narrow convert must saturate.
_INT8_TO_UINT8_SEEDS = (-1, -2, -64, -127)
_UINT8_TO_INT8_SEEDS = (128, 200, 255, 127)
_SIGNED_TO_INT8_SEEDS = (128, -128, 200, -200, 32767, -32767)
_INT16_TO_UINT8_SEEDS = (-1, -2, -64, -127)
_INT32_TO_UINT16_SEEDS = (-1, -2, -64, -32768)


def typecast_golden(variant: QuasarSfpuVariant, src_A: torch.Tensor) -> torch.Tensor:
    """The heavyweight golden for one typecast variant: the copy into Dest, the
    SFPU cast, and the pack."""
    # The Dest format the SFPU loads. A Float16_b input copied through SrcA into
    # a 32-bit Dest lands there as fp32. A narrow integer unpacks to Dest in its
    # own format even when Dest is 32-bit, and every such variant casts to a
    # 32-bit format, which a 32-bit Dest stores the same way.
    dest_format = variant.sfpu_src
    if dest_format == DataFormat.Float16_b and variant.dest_acc == DestAccumulation.Yes:
        dest_format = DataFormat.Float32
    golden = get_golden(
        SfpuSpec(
            Typecast(variant.sfpu_src, variant.sfpu_dst),
            unpack_to_dest=variant.unpack_to_dest,
        ),
        QUASAR,
    )
    formats = variant.formats
    return golden.run(
        src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=dest_format in (DataFormat.Float32, DataFormat.Int32),
        dest_format=dest_format,
    )


# The float ops of the main family the heavyweight golden models, each as the kernel runs it.
HEAVYWEIGHT_UNARY_OPS = {
    MathOperation.Abs: Abs(),
    MathOperation.Square: Square(),
    MathOperation.Neg: Negative(),
    MathOperation.Signbit: Signbit(),
    MathOperation.EqualZero: ZeroComp(ZeroCompare.EQUAL),
    MathOperation.NotEqualZero: ZeroComp(ZeroCompare.NOT_EQUAL),
    MathOperation.LessThanZero: ZeroComp(ZeroCompare.LESS),
    MathOperation.GreaterThanZero: ZeroComp(ZeroCompare.GREATER),
    MathOperation.LessThanEqualZero: ZeroComp(ZeroCompare.LESS_EQUAL),
    MathOperation.GreaterThanEqualZero: ZeroComp(ZeroCompare.GREATER_EQUAL),
    MathOperation.Floor: Rounding(RoundingOp.FLOOR),
    MathOperation.Ceil: Rounding(RoundingOp.CEIL),
    MathOperation.Trunc: Rounding(RoundingOp.TRUNC),
    MathOperation.Frac: Rounding(RoundingOp.FRAC),
    MathOperation.Round: Rounding(RoundingOp.ROUND),
    MathOperation.ReluMin: ReluMin(RELU_MIN_THRESHOLD),
    MathOperation.ReluMax: ReluMax(RELU_MAX_THRESHOLD),
    MathOperation.Lrelu: Lrelu(),
    MathOperation.Clamp: Clamp(),
    # p = 0, where the kernel keeps every datum and scales it.
    MathOperation.Dropout: Dropout(DROPOUT_SCALE),
    # Whole-tile ops, each tile with its own chain (first = true).
    MathOperation.Cumsum: Cumsum(),
    MathOperation.Ema: Ema(EMA_ALPHA_BITS, EMA_BETA_BITS, chain=EmaChain.TILE),
    # relu_tile runs relu_min with a zero threshold.
    MathOperation.Relu: ReluMin(0.0),
    # The rest as the function each kernel approximates, rounded once to fp32.
    MathOperation.Rsqrt: MathFunction(UnaryFunction.RSQRT),
    MathOperation.Reciprocal: MathFunction(UnaryFunction.RECIPROCAL),
    MathOperation.Sqrt: MathFunction(UnaryFunction.SQRT),
    MathOperation.Log: MathFunction(UnaryFunction.LOG),
    MathOperation.LogWithBase: MathFunction(UnaryFunction.LOG2),
    MathOperation.Log10: MathFunction(UnaryFunction.LOG10),
    MathOperation.Erfinv: MathFunction(UnaryFunction.ERFINV),
    MathOperation.Tanh: MathFunction(UnaryFunction.TANH),
    MathOperation.Sigmoid: MathFunction(UnaryFunction.SIGMOID),
    MathOperation.Silu: MathFunction(UnaryFunction.SILU),
    MathOperation.Hardmish: MathFunction(UnaryFunction.HARDMISH),
    MathOperation.Mish: MathFunction(UnaryFunction.MISH),
    MathOperation.Tanhshrink: MathFunction(UnaryFunction.TANHSHRINK),
    MathOperation.Softplus: MathFunction(UnaryFunction.SOFTPLUS),
    MathOperation.Softsign: MathFunction(UnaryFunction.SOFTSIGN),
    MathOperation.I0: MathFunction(UnaryFunction.I0),
    MathOperation.Erf: MathFunction(UnaryFunction.ERF),
    MathOperation.Erfc: MathFunction(UnaryFunction.ERFC),
    MathOperation.Digamma: MathFunction(UnaryFunction.DIGAMMA),
    MathOperation.Sin: MathFunction(UnaryFunction.SIN),
    MathOperation.Cos: MathFunction(UnaryFunction.COS),
    MathOperation.Tan: MathFunction(UnaryFunction.TAN),
    MathOperation.Acosh: MathFunction(UnaryFunction.ACOSH),
    MathOperation.Asinh: MathFunction(UnaryFunction.ASINH),
    MathOperation.Atanh: MathFunction(UnaryFunction.ATANH),
    MathOperation.Atan: MathFunction(UnaryFunction.ATAN),
    MathOperation.Asin: MathFunction(UnaryFunction.ASIN),
    MathOperation.Acos: MathFunction(UnaryFunction.ACOS),
    MathOperation.Gelu: MathFunction(UnaryFunction.GELU),
}


def _heavyweight_unary_op(mathop: MathOperation, approx_mode: ApproximationMode):
    """The heavyweight op of `mathop`. Exp is the only one whose path the
    approximation mode picks."""
    if mathop == MathOperation.Exp:
        return Exp(approx_mode)
    return HEAVYWEIGHT_UNARY_OPS[mathop]


def _variant_dest_format(variant: QuasarSfpuVariant) -> DataFormat:
    """The Dest format the SFPU loads. A Float16_b input copied into a 32-bit
    Dest lands there as fp32."""
    if (
        variant.sfpu_src == DataFormat.Float16_b
        and variant.dest_acc == DestAccumulation.Yes
    ):
        return DataFormat.Float32
    return variant.sfpu_src


def _heavyweight_unary(mathop: MathOperation, variant: QuasarSfpuVariant) -> bool:
    """Whether the heavyweight golden models this op on this route: a float
    input and a Float32 or Float16_b Dest, or a comparison or signbit on an
    integer Dest.

    Signbit on a Float16_b Dest stays on UnarySFPUGolden. Its stimuli hold a
    NaN of each sign, which a 16-bit Dest keeps, but the golden's bf16 casts
    (the L1 decode, and torch's fp32 to bf16) give every NaN one sign.
    """
    dest_format = _variant_dest_format(variant)
    if mathop in COMP_FORMAT_OPS and dest_format.is_integer():
        # The comparisons and signbit on an integer Dest, which is 32-bit
        # exactly when dest_acc is on.
        return dest_format.is_32_bit() == (variant.dest_acc == DestAccumulation.Yes)
    return (
        (mathop in HEAVYWEIGHT_UNARY_OPS or mathop == MathOperation.Exp)
        and format_dict[variant.formats.input_format].is_floating_point
        and dest_format in (DataFormat.Float32, DataFormat.Float16_b)
        and not (
            mathop == MathOperation.Signbit and dest_format == DataFormat.Float16_b
        )
    )


def unary_golden(
    variant: QuasarSfpuVariant,
    mathop: MathOperation,
    approx_mode: ApproximationMode,
    src_A: torch.Tensor,
    input_dimensions: List[int],
) -> torch.Tensor:
    """The heavyweight golden for one main-family float variant: the copy into
    Dest, the SFPU op, and the pack.

    A layout-sensitive op runs on the tiles the device gets, and its result is
    untilized as the device's is. Those are the chains down a tile's columns,
    whose Simplified model is bit for bit the Granular one and much faster.
    """
    dest_format = _variant_dest_format(variant)
    golden = get_golden(
        SfpuSpec(
            _heavyweight_unary_op(mathop, approx_mode),
            unpack_to_dest=variant.unpack_to_dest,
        ),
        QUASAR,
    )
    formats = variant.formats
    tiled = mathop in LAYOUT_SENSITIVE_OPS
    result = golden.run(
        _tilized(src_A, input_dimensions, formats.input_format) if tiled else src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        sfpu_model=SfpuModel.Simplified if tiled else SfpuModel.Granular,
    )
    if tiled:
        return untilize_block(result, formats.output_format, input_dimensions).flatten()
    return result


def _tilized(
    values: torch.Tensor, input_dimensions: List[int], fmt: DataFormat
) -> torch.Tensor:
    """`values`, row major, in the tile order the device reads from L1."""
    return tilize_block(values, input_dimensions, fmt).flatten().to(format_dict[fmt])


def unary_max_min_golden(
    variant: QuasarSfpuVariant,
    mathop: MathOperation,
    scalar,
    sign_magnitude: bool,
    src_A: torch.Tensor,
) -> torch.Tensor:
    """The heavyweight golden for one unary max/min variant against `scalar`."""
    extremum = (
        Extremum.MAX
        if mathop in (MathOperation.UnaryMax, MathOperation.UnaryMaxInt32)
        else Extremum.MIN
    )
    dest_format = _variant_dest_format(variant)
    golden = get_golden(
        SfpuSpec(UnaryMaxMin(extremum, scalar), unpack_to_dest=variant.unpack_to_dest),
        QUASAR,
    )
    formats = variant.formats
    return golden.run(
        src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        twos_complement=mathop in UNARY_MAX_MIN_INT32_OPS and not sign_magnitude,
    )


def _prepare_typecast_input(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    src_format: DataFormat,
    dst_format: DataFormat,
) -> torch.Tensor:
    """Pick stimuli that round-trip cleanly through both endpoints, so the identity
    golden matches the hardware conversion element-for-element."""
    if src_format.is_integer() or dst_format.is_integer():
        # At least one integer endpoint. Constrain the raw stimulus (which spans the full
        # format range) to an integer-valued band that BOTH endpoints represent exactly, so
        # the hardware's round-nearest-even and the golden's torch cast agree everywhere:
        #  - non-negative if either endpoint is unsigned (the hardware clamps negatives to 0);
        #  - capped to the narrowest endpoint: Int8 -> 127; UInt8 -> 255; a Float16_b/Float16
        #    (bf16/fp16) endpoint is integer-exact only up to 256, so cap there; otherwise a
        #    wide band.
        # Normalising first makes this independent of the raw stimulus range (otherwise
        # scaling a full-range int32 overflows to INT32_MIN).
        formats = (src_format, dst_format)
        has_unsigned = any(f in (DataFormat.UInt8, DataFormat.UInt16) for f in formats)
        if DataFormat.Int8 in formats:
            # Quasar's Int8 is sign-magnitude, so it spans [-127, 127] with no -128. Tightest
            # endpoint in this matrix, and 127 stays integer-exact in every other endpoint.
            cap = 127.0
        elif DataFormat.UInt8 in formats:
            cap = 255.0
        elif any(f in (DataFormat.Float16_b, DataFormat.Float16) for f in formats):
            cap = 200.0  # bf16/fp16 is integer-exact only to 256
        else:
            cap = 1000.0
        lo = 0.0 if has_unsigned else -cap

        af = src_A.to(torch.float32)
        span = af.max() - af.min()
        norm = (af - af.min()) / span if span > 0 else torch.zeros_like(af)
        vals = lo + norm * (cap - lo)
        result = vals.round().to(format_dict[src_format])

        # Int32 → Float16_b: plant bf16 spacing-boundary integers (and their negatives)
        # so FP32_TO_FP16B nearest-even is actually exercised. The random band above
        # stays in [-200, 200], which is integer-exact in bf16 and would not catch a
        # missing or wrong rounding step.
        if _is_int32_to_fp16b(src_format, dst_format):
            flat = result.flatten()
            seeds = list(_INT32_TO_FP16B_RNE_BOUNDARIES) + [
                -v for v in _INT32_TO_FP16B_RNE_BOUNDARIES
            ]
            for i, seed in enumerate(seeds):
                if i < flat.numel():
                    flat[i] = seed
            result = flat.reshape(result.shape)

        if _is_uint16_to_fp32(src_format, dst_format):
            flat = result.flatten()
            for i, seed in enumerate(_UINT16_TO_FP32_SEEDS):
                if i < flat.numel():
                    flat[i] = seed
            result = flat.reshape(result.shape)

        int8_uint8_seeds = None
        if src_format == DataFormat.Int8 and dst_format == DataFormat.UInt8:
            int8_uint8_seeds = _INT8_TO_UINT8_SEEDS
        elif src_format == DataFormat.UInt8 and dst_format == DataFormat.Int8:
            int8_uint8_seeds = _UINT8_TO_INT8_SEEDS
        elif dst_format == DataFormat.Int8 and src_format in (
            DataFormat.Int32,
            DataFormat.Int16,
        ):
            int8_uint8_seeds = _SIGNED_TO_INT8_SEEDS
        elif src_format == DataFormat.Int16 and dst_format == DataFormat.UInt8:
            int8_uint8_seeds = _INT16_TO_UINT8_SEEDS
        elif src_format == DataFormat.Int32 and dst_format == DataFormat.UInt16:
            int8_uint8_seeds = _INT32_TO_UINT16_SEEDS
        if int8_uint8_seeds is not None:
            flat = result.flatten()
            for i, seed in enumerate(int8_uint8_seeds):
                if i < flat.numel():
                    flat[i] = seed
            result = flat.reshape(result.shape)
        return result

    # Float endpoints: log-uniform magnitudes inside both formats' representable ranges,
    # so values stay accurate through the narrowing cast.
    input_cap = format_elem_max(src_format) * _RANGE_SAFETY_FACTOR
    output_cap = format_elem_max(dst_format) * _RANGE_SAFETY_FACTOR
    min_magnitude, max_magnitude = compute_safe_input_magnitude_range(
        src_format,
        dst_format,
        input_magnitude_cap=input_cap,
        output_magnitude_cap=output_cap,
    )
    return apply_log_uniform_magnitudes(
        src_A,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=src_format,
        sign_source=src_B,
    )


# ---------------------------------------------------------------------------
# Per-operation sweep configuration.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OpConfig:
    mathop: MathOperation
    input_dims: tuple  # list of [H, W] dimensions
    dest_sync_modes: tuple  # DestSync values to sweep
    uniform_spec: bool = False


# Dest Half + FP32 dest holds 4 tiles of 32x32, so the Quasar unary perf size is
# [64, 64] (4 tiles); the WH/BH unary and typecast perf tests sweep it as well.
TENSOR_DIMS = ([32, 32], [64, 64])
PERF_INPUT_DIMENSIONS_UNARY = [[64, 64]]
DEST_SYNC_MODES = (DestSync.Half, DestSync.Full)
_APPROX_MATHOPS = (
    MathOperation.Erf,
    MathOperation.Exp,
    MathOperation.Gelu,
    MathOperation.Log,
    MathOperation.LogWithBase,
    MathOperation.Log10,
    MathOperation.Reciprocal,
    MathOperation.Rsqrt,
    MathOperation.Softsign,
    MathOperation.Mish,
)
_QSR_EXTRA_MATHOPS = (
    MathOperation.Relu,
    MathOperation.Cumsum,
    MathOperation.Cumprod,
    MathOperation.Ema,
    MathOperation.Dropout,
    MathOperation.Log10,
)
_BH_UNARY_OPS = sfpu_unary_ops()

# int32_to_int8 is SFP_STOCH_RND mode 13. ttsim reports that mode as unimplemented.
# Float sources use the direct sign-magnitude convert and stay enabled.
_TTSIM_INT32_TO_INT8_SOURCES = (DataFormat.Int16, DataFormat.UInt8, DataFormat.Int32)
_TTSIM_INT32_TO_INT8_REASON = (
    "Quasar ttsim does not implement tensix_sfp_stoch_rnd instr_mod1=13 "
    "(int32_to_int8). Int16, UInt8, and Int32 to Int8 stay covered on silicon."
)


def _skip_ttsim_int32_to_int8(mathop, formats):
    if (
        mathop == MathOperation.Typecast
        and formats.output_format == DataFormat.Int8
        and formats.input_format in _TTSIM_INT32_TO_INT8_SOURCES
        and TestTargetConfig().runs_on_ttsim()
    ):
        pytest.skip(_TTSIM_INT32_TO_INT8_REASON)


OP_CONFIGS = [
    OpConfig(MathOperation.Abs, TENSOR_DIMS, DEST_SYNC_MODES),
    OpConfig(MathOperation.Square, TENSOR_DIMS, DEST_SYNC_MODES),
    OpConfig(MathOperation.Rsqrt, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # Nonlinear ops: identical [32,32]/[64,64] × Half/Full × uniform-spec sweep.
    OpConfig(MathOperation.Exp, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Gelu, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Relu, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    *[
        OpConfig(op, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True)
        for op in RELU_CC_OPS
    ],
    OpConfig(MathOperation.Reciprocal, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Sqrt, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Log, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(
        MathOperation.LogWithBase, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True
    ),
    OpConfig(MathOperation.Log10, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # On fp32 Dest, shares the log kernel's calculate_log_body.
    OpConfig(MathOperation.Erfinv, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Tanh, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Sigmoid, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Silu, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # Reaches hardmish through SFPU_UNARY_INIT(hardmish), the Compute API's hardmish_tile_init.
    OpConfig(MathOperation.Hardmish, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Mish, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Tanhshrink, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Clamp, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Neg, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # p = 0 only (golden x * 2.0); seeding is test_dropout_reseed_quasar, p = 1 the fuser YAMLs.
    OpConfig(MathOperation.Dropout, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Softplus, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Softsign, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # Reaches calculate_i0 through SFPU_UNARY_INIT(i0), the Compute API's i0_tile_init.
    OpConfig(MathOperation.I0, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Erf, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Erfc, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    OpConfig(MathOperation.Digamma, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    *[OpConfig(op, TENSOR_DIMS, DEST_SYNC_MODES) for op in UNARY_MAX_MIN_OPS],
    # Column-wise cumulative sum: a whole-tile op (VectorMode::RC_custom, one call per
    # tile) whose running total lives in LREG4-7 between calls. Every tile is swept with
    # first=true, which zeroes that carry, so tiles are independent; covering the
    # cross-tile carry (first=false) needs the shared C++ source to thread
    # `first = (i == 0)` through its tile loop, so it is a follow-on.
    OpConfig(MathOperation.Cumsum, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # The cumsum walk with a product step: carry seeded 1.0 per tile (first=true).
    OpConfig(MathOperation.Cumprod, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # Whole-tile like cumsum, carry zeroed per tile. Like ema_tile, the result lands one Dest tile after the
    # input (EMA_OUTPUT_TILE_DELTA = 1), so each input tile takes two Dest tiles.
    OpConfig(MathOperation.Ema, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True),
    # Trigonometry / inverse-hyperbolic ops: same matrix as the other transcendentals,
    # fed a uniform [0, 1] stimulus that prepare_trig_inputs maps into each op's domain.
    *[
        OpConfig(op, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True)
        for op in TRIGONOMETRY_OPS
    ],
    *[
        OpConfig(op, TENSOR_DIMS, DEST_SYNC_MODES, uniform_spec=True)
        for op in ROUNDING_OPS
    ],
] + [OpConfig(op, TENSOR_DIMS, DEST_SYNC_MODES) for op in COMP_FORMAT_OPS]

OP_CONFIG_BY_MATHOP = {cfg.mathop: cfg for cfg in OP_CONFIGS}

COMP_MATHOPS = list(COMP_FORMAT_OPS)
INT32_MATHOPS = list(UNARY_MAX_MIN_INT32_OPS)
QSR_EXTRA_MATHOPS = [
    cfg.mathop for cfg in OP_CONFIGS if cfg.mathop in _QSR_EXTRA_MATHOPS
]
_NON_MAIN_MATHOPS = set(INT32_MATHOPS + QSR_EXTRA_MATHOPS)
MAIN_MATHOPS = [
    cfg.mathop
    for cfg in OP_CONFIGS
    if cfg.mathop in _BH_UNARY_OPS and cfg.mathop not in _NON_MAIN_MATHOPS
]
# The Wormhole/Blackhole perf sweep gives these ops their Float32-input rows from the shared copy.
assert set(MAIN_MATHOPS) == QUASAR_MAIN_UNARY_OPS, (
    "update QUASAR_MAIN_UNARY_OPS in helpers/sfpu_domains.py to match MAIN_MATHOPS: "
    f"{sorted(op.name for op in set(MAIN_MATHOPS) ^ QUASAR_MAIN_UNARY_OPS)}"
)


def _assert_op_format_pairs_partition_configs():
    """Keep every configured (op, format) pair in exactly one primary family."""
    families = (
        (MAIN_MATHOPS, SFPU_UNARY_FORMATS),
        (COMP_MATHOPS, SFPU_COMP_EXTRA_FORMATS),
        (INT32_MATHOPS, SFPU_INT32_FORMATS),
        (QSR_EXTRA_MATHOPS, SFPU_UNARY_FORMATS),
    )
    invalid = {}
    for cfg in OP_CONFIGS:
        for formats in formats_for_op(cfg):
            memberships = sum(
                cfg.mathop in family_ops and formats in family_formats
                for family_ops, family_formats in families
            )
            if memberships != 1:
                invalid[f"{cfg.mathop.name}:{formats}"] = memberships
    assert (
        not invalid
    ), f"OP_CONFIGS (op, format) membership must be exactly one: {invalid}"


# Float formats whose 16-bit Dest route gets an explicit MOVA2D (FPU datacopy) signbit variant.
SIGNBIT_MOVA2D_FORMATS = (DataFormat.Float16_b,)


def signbit_fpu_route_variants() -> List[QuasarSfpuVariant]:
    """
    Signbit variants that reach Dest through the FPU datacopy instead of Unpack-to-Dest.

    The default dedup keeps Unpack-to-Dest for every signbit state, so -0.0 (and -NaN) never cross the
    FPU datacopy, the route a default copy_tile takes and the one that flushed -0.0 on WH/BH. This adds
    every FPU route of the full format-route sweep (ELWADD into a 32-bit Dest) plus a MOVA2D route into
    a 16-bit Dest, which the resolver never picks because a direct unpack is always valid there. The
    ELWADD routes do drop the sign of -0.0 and -NaN; see _drops_zero_and_nan_sign.
    """
    variants = [
        variant
        for variant in generate_quasar_sfpu_format_variants(
            MathOperation.Signbit,
            formats_for_op(OP_CONFIG_BY_MATHOP[MathOperation.Signbit]),
            full_format_route_sweep=True,
        )
        if variant.uses_fpu
    ]
    for fmt in SIGNBIT_MOVA2D_FORMATS:
        assert is_valid_quasar_fpu_path(fmt, fmt, fmt, DestAccumulation.No)
        variants.append(
            QuasarSfpuVariant(
                formats=InputOutputFormat(fmt, fmt),
                dest_acc=DestAccumulation.No,
                unpack_to_dest=False,
                unpack_dst=fmt,
                sfpu_src=fmt,
                sfpu_dst=fmt,
                pack_src=fmt,
            )
        )
    return variants


def formats_for_op(cfg: OpConfig) -> List[InputOutputFormat]:
    """Float formats for every op, plus the integer/UInt16 formats only COMP_FORMAT_OPS sweep."""
    if cfg.mathop in COMP_FORMAT_OPS:
        return SFPU_UNARY_FORMATS + SFPU_COMP_EXTRA_FORMATS
    if cfg.mathop in UNARY_MAX_MIN_INT32_OPS:
        return SFPU_INT32_FORMATS
    return SFPU_UNARY_FORMATS


_assert_op_format_pairs_partition_configs()


# Ops whose Quasar kernel ignores approx_mode and always runs one path, labelled with that path.
# Sqrt: calculate_sqrt forwards to _calculate_sqrt_, which ignores APPROXIMATION_MODE.
_FIXED_APPROX_MATHOPS = {MathOperation.Sqrt: ApproximationMode.Yes}


def _approx_modes_for_mathop(mathop):
    if mathop in _FIXED_APPROX_MATHOPS:
        return [_FIXED_APPROX_MATHOPS[mathop]]
    if mathop in _APPROX_MATHOPS:
        return [ApproximationMode.No, ApproximationMode.Yes]
    return [ApproximationMode.No]


def _float_formats_for_mathop(mathop):
    return unique_quasar_sfpu_formats(
        generate_quasar_sfpu_format_variants(mathop, SFPU_UNARY_FORMATS)
    )


def _comp_formats_for_mathop(mathop):
    return unique_quasar_sfpu_formats(
        generate_quasar_sfpu_format_variants(mathop, SFPU_COMP_EXTRA_FORMATS)
    )


def _int32_formats_for_mathop(mathop):
    return unique_quasar_sfpu_formats(
        generate_quasar_sfpu_format_variants(mathop, SFPU_INT32_FORMATS)
    )


def _dest_acc_for_mathop_formats(mathop, formats):
    return quasar_sfpu_dest_acc_modes(
        generate_quasar_sfpu_format_variants(
            mathop, formats_for_op(OP_CONFIG_BY_MATHOP[mathop])
        ),
        formats,
    )


# Float16_b into a 32-bit Dest goes through FPU datacopy widening (ELWADD with a dummy SrcB dvalid). It presents
# the same SFPU state as the Float32 Unpack-to-Dest route, so the per-state dedup drops it, but its unpack and
# datacopy cost differ, and it is the route production unary ops on a bf16 operand with fp32 dest acc take.
# The main family keeps it; Wormhole/Blackhole sweep Float16_b at both Dest modes too.
_FPU_WIDENING_FORMATS = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)


def _main_dest_acc_for_mathop_formats(mathop, formats):
    dest_acc_modes = _dest_acc_for_mathop_formats(mathop, formats)
    if formats != _FPU_WIDENING_FORMATS:
        return dest_acc_modes
    all_routes = generate_quasar_sfpu_format_variants(
        mathop, [formats], full_format_route_sweep=True
    )
    return dest_acc_modes + [
        dest_acc
        for dest_acc in quasar_sfpu_dest_acc_modes(all_routes, formats)
        if dest_acc not in dest_acc_modes
    ]


def _typecast_variants():
    return generate_quasar_sfpu_format_variants(
        MathOperation.Typecast,
        [InputOutputFormat(case.src, case.dst) for case in TYPECAST_CASES],
    )


def typecast_formats():
    return unique_quasar_sfpu_formats(_typecast_variants())


def _dest_acc_for_typecast_formats(formats):
    return quasar_sfpu_dest_acc_modes(_typecast_variants(), formats)


# 0 and 1 (no walk), then every shape of the bit walk: one set bit, two, a single high bit, all set.
POWER_ITERATIVE_EXPONENTS = [0, 1, 2, 3, 5, 8, 17, 31]
# Base magnitudes: the largest exponent neither overflows fp32 nor reaches its denormals.
POWER_ITERATIVE_BASE_MAGNITUDES = (0.5, 1.75)


def prepare_power_iterative_inputs(
    src_A: torch.Tensor, input_format: DataFormat
) -> torch.Tensor:
    """Bases distinct per row, signs alternating, with both zeros and +/-1.0 at the front, so a row
    pair written to the wrong Dest rows cannot match the model."""
    low, high = POWER_ITERATIVE_BASE_MAGNITUDES
    magnitudes = torch.linspace(low, high, src_A.numel(), dtype=torch.float64)
    signs = torch.where(torch.arange(src_A.numel()) % 2 == 0, 1.0, -1.0)
    flat = (magnitudes * signs).to(format_dict[input_format])
    flat[:4] = torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=flat.dtype)
    return flat.reshape(src_A.shape)


def power_iterative_expected(
    src: torch.Tensor, exponent: int, output_format: DataFormat
) -> torch.Tensor:
    """calculate_unary_power_iterative in fp32, in the kernel's multiply order (torch.pow differs in
    the last bits). SFPMUL gives +0.0 for every zero product, so (-0.0)^n is +0.0 above n = 1.
    """

    def sfpmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        product = a * b
        return torch.where(product == 0, torch.zeros_like(product), product)

    base = src.flatten().to(torch.float32)
    if exponent == 0:
        result = torch.ones_like(base)
    else:
        result = base.clone()
        square = base.clone()
        remaining = exponent - 1
        while remaining:
            if remaining & 1:
                result = sfpmul(result, square)
            remaining >>= 1
            if remaining:
                square = sfpmul(square, square)
    if output_format == DataFormat.Float16_b:
        # The store into a 16-bit Dest keeps the top 16 bits of the fp32 result.
        truncated = result.contiguous().view(torch.int32) & ~0xFFFF
        result = truncated.view(torch.float32)
    return result.to(format_dict[output_format])


def run_eltwise_unary_sfpu_quasar(
    formats,
    dest_acc,
    mathop,
    approx_mode,
    input_dimensions,
    dest_sync=DestSync.Half,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    max_min_scalar=None,
    max_min_sign_magnitude=False,
    format_variant=None,
    compute_api_kernels=False,
    inverse_trig_edges=False,
    power_iterative_exponent=None,
    power_iterative_runtime=False,
    zero_comp_edges=False,
    sigmoid_edges=False,
    int32_case=None,
    sfpu_iterations=None,
    softplus_params=None,
):
    """Shared unary SFPU runner for the functional and perf tests.

    *format_variant* overrides the resolved route, for routes the resolver never picks.
    *compute_api_kernels* runs exp and square through ``calculate_exponential`` / ``calculate_square`` instead of
    the op types; perf ids always do. Sigmoid and silu go through the init-function overload of
    llk_math_eltwise_unary_sfpu_init and ``calculate_sigmoid`` / ``calculate_silu``.
    *inverse_trig_edges* swaps the stimulus for prepare_inverse_trig_edge_inputs.
    *power_iterative_exponent* sets the exponent and swaps in the power_iterative stimulus and model;
    *power_iterative_runtime* has the kernel see it as a runtime value.
    *zero_comp_edges* swaps it for prepare_zero_comp_edge_inputs and the golden for zero_comp_expected.
    *sigmoid_edges* swaps the stimulus for prepare_sigmoid_edge_inputs and holds the result to assert_sigmoid_edge_result.
    *int32_case* (an :class:`Int32TwosComplementCase`) supplies the stimuli, kernel parameters
    and exact integer reference of an Int32 run, staged as two's complement or, with its
    *sign_magnitude*, as sign-magnitude words.
    *sfpu_iterations* runs that many SFPU iterations per face; the elements past them must come back unchanged.
    *softplus_params* (beta, threshold) replaces softplus's defaults in the kernel and the golden.
    """
    if format_variant is None:
        format_variant = resolve_quasar_sfpu_variant(mathop, formats, dest_acc)
    assert (
        format_variant is not None
    ), f"no Quasar SFPU variant for {mathop} {formats} dest_acc={dest_acc}"
    assert isinstance(format_variant, QuasarSfpuVariant)
    formats = format_variant.formats
    dest_acc = format_variant.dest_acc
    is_typecast = mathop == MathOperation.Typecast
    _skip_ttsim_int32_to_int8(mathop, formats)
    if is_typecast and not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight typecast golden")
    # The edge-case runs keep their own exact models.
    heavyweight = (
        _heavyweight_unary(mathop, format_variant)
        and int32_case is None
        and power_iterative_exponent is None
        and not (inverse_trig_edges or zero_comp_edges or sigmoid_edges)
    )
    if (heavyweight or mathop in UNARY_MAX_MIN_OPS) and not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight unary golden")

    cfg = OP_CONFIG_BY_MATHOP.get(mathop)
    spec = (
        StimuliSpec.uniform(low=0.0, high=1.0)
        if (cfg is not None and cfg.uniform_spec and not is_typecast)
        else None
    )
    is_max_min = mathop in UNARY_MAX_MIN_OPS
    if is_max_min:
        default_scalar = (
            INT_MAXMIN_SCALAR
            if mathop in UNARY_MAX_MIN_INT32_OPS
            else UNARY_MAX_MIN_VALUE
        )
        scalar = default_scalar if max_min_scalar is None else max_min_scalar
        spec = unary_max_min_stimuli_spec(mathop, scalar)
    if int32_case is not None:
        spec = StimuliSpec.custom(values=[float(v) for v in int32_case.values], seed=0)
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    if int32_case is not None and int32_case.plant_int_min:
        face_size = src_A.numel() // (tile_cnt_A * MAX_NUM_FACES)
        src_A.view(-1, face_size)[:, len(int32_case.values)] = _INT32_MIN

    if is_typecast:
        src_A = _prepare_typecast_input(
            src_A, src_B, formats.input_format, formats.output_format
        )
    elif power_iterative_exponent is not None:
        src_A = prepare_power_iterative_inputs(src_A, formats.input_format)
    elif not is_max_min and int32_case is None:
        src_A = prepare_unary_inputs(
            mathop, src_A, src_B, formats.input_format, formats.output_format
        )
    if inverse_trig_edges:
        src_A = prepare_inverse_trig_edge_inputs(src_A, mathop, formats.input_format)
    if zero_comp_edges:
        src_A = prepare_zero_comp_edge_inputs(
            src_A, src_B, formats.input_format, formats.output_format
        )
    if sigmoid_edges:
        src_A = prepare_sigmoid_edge_inputs(src_A, formats.input_format)

    num_faces = MAX_NUM_FACES

    if not is_perf:
        if is_typecast:
            golden_tensor = (
                typecast_golden(format_variant, src_A)
                if should_compute_direct_golden()
                else None
            )
        elif int32_case is not None:
            golden_tensor = torch.tensor(
                [int32_case.reference(int(x)) for x in src_A.flatten().tolist()],
                dtype=format_dict[formats.output_format],
            )
            if int32_case.sign_magnitude:
                golden_tensor = int32_to_smag32(golden_tensor)
        elif is_max_min:
            golden_tensor = (
                unary_max_min_golden(
                    format_variant, mathop, scalar, max_min_sign_magnitude, src_A
                )
                if should_compute_direct_golden()
                else None
            )
        elif mathop == MathOperation.Heaviside:
            golden_tensor = heaviside_expected(src_A, format_variant)
        elif mathop in FLOAT_CLASS_PREDICATES:
            golden_tensor = float_class_expected(mathop, src_A, formats.output_format)
        elif sigmoid_edges:
            golden_tensor = sigmoid_edge_expected(mathop, src_A)
        elif inverse_trig_edges:
            golden_tensor = inverse_trig_expected(mathop, src_A, formats.output_format)
        elif power_iterative_exponent is not None:
            golden_tensor = power_iterative_expected(
                src_A, power_iterative_exponent, formats.output_format
            )
        elif zero_comp_edges:
            golden_tensor = zero_comp_expected(mathop, src_A, format_variant)
        elif heavyweight:
            golden_tensor = (
                unary_golden(
                    format_variant,
                    mathop,
                    approx_mode,
                    (
                        _elwadd_datacopy_dest_image(src_A)
                        if _drops_zero_and_nan_sign(mathop, format_variant)
                        else src_A
                    ),
                    input_dimensions,
                )
                if should_compute_direct_golden()
                else None
            )
        elif format_dict[formats.input_format].is_floating_point:
            generate_golden = get_golden_generator(UnarySFPUGolden)
            golden_tensor = generate_golden(
                mathop,
                (
                    _elwadd_datacopy_dest_image(src_A)
                    if _drops_zero_and_nan_sign(mathop, format_variant)
                    else src_A
                ),
                formats.output_format,
                dest_acc,
                formats.input_format,
                input_dimensions,
            )
        else:
            # Integer-input ops (Int32/Int16/UInt16 — currently COMP_FORMAT_OPS): apply the
            # UnarySFPUGolden op element-wise instead of through its __call__. __call__ runs a
            # float-only pipeline (float dst, tilize, FTZ) that would mangle integer values; applying
            # the op per element keeps integers intact, and for an element-wise op row-major order
            # already matches the packed result. A non-element-wise integer op would need its own path.
            ops = UnarySFPUGolden().ops
            op_res = [ops[mathop](x) for x in src_A.flatten().tolist()]
            golden_tensor = torch.tensor(
                op_res, dtype=format_dict[formats.output_format]
            )

    if softplus_params is not None:
        beta, threshold = softplus_params
        golden_tensor = (
            torch.nn.functional.softplus(
                src_A.to(torch.float32), beta=beta, threshold=threshold
            )
            .to(golden_tensor.dtype)
            .reshape(golden_tensor.shape)
        )

    if sfpu_iterations is not None:
        untouched = _untouched_by_iterations(src_A.numel(), sfpu_iterations)
        if not is_perf:
            golden_tensor = torch.where(
                untouched.reshape(golden_tensor.shape),
                src_A.reshape(golden_tensor.shape).to(golden_tensor.dtype),
                golden_tensor,
            )

    is_layout_sensitive = mathop in LAYOUT_SENSITIVE_OPS
    device_src_A = (
        _tilized(src_A, input_dimensions, formats.input_format)
        if is_layout_sensitive
        else src_A
    )
    if int32_case is not None and int32_case.sign_magnitude:
        device_src_A = int32_to_smag32(device_src_A)

    unpack_to_dest = format_variant.unpack_to_dest
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(dest_sync),
            (
                TYPECAST_FORMATS(
                    input_format=format_variant.sfpu_src,
                    output_format=format_variant.sfpu_dst,
                )
                if is_typecast
                else TYPECAST_FORMATS()
            ),
            *(
                [
                    SFPU_UNARY_MAX_MIN_SCALAR(
                        int(max_min_scalar)
                        if mathop in UNARY_MAX_MIN_INT32_OPS
                        else float(max_min_scalar)
                    )
                ]
                if is_max_min and max_min_scalar is not None
                else []
            ),
            *(
                [SFPU_UNARY_MAX_MIN_SIGN_MAGNITUDE(True)]
                if is_max_min and max_min_sign_magnitude
                else []
            ),
            # Perf ids time the kernels the compute API calls.
            *(
                [compile_only(SFPU_COMPUTE_API_KERNELS(True))]
                if compute_api_kernels or is_perf
                else []
            ),
            *(
                [
                    SFPU_POWER_ITERATIVE_EXPONENT(
                        power_iterative_exponent, power_iterative_runtime
                    )
                ]
                if power_iterative_exponent is not None
                else []
            ),
            *([INP_FLOAT32()] if _inp_float32(mathop, formats) else []),
            *(int32_case.templates if int32_case is not None else []),
            *(
                [SFPU_TEST_ITERATIONS(sfpu_iterations)]
                if sfpu_iterations is not None
                else []
            ),
            *(
                [SFPU_SOFTPLUS_PARAMS(*softplus_params)]
                if softplus_params is not None
                else []
            ),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
        ],
        "variant_stimuli": StimuliConfig(
            device_src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            twos_complement=(
                int32_case is not None
                or (mathop in UNARY_MAX_MIN_INT32_OPS and not max_min_sign_magnitude)
            ),
        ),
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }
    test_config_kwargs["templates"] += op_types_templates()

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )

    format_variant.apply_formats(configuration.formats_config)

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    if is_layout_sensitive:
        res_tensor = untilize_block(
            res_tensor, formats.output_format, input_dimensions
        ).flatten()

    if sigmoid_edges:
        assert_sigmoid_edge_result(
            mathop, src_A, res_tensor, golden_tensor, format_variant
        )
        return

    if inverse_trig_edges:
        # The suite tolerance and its PCC have no verdict for a golden with NaN and infinite lanes.
        assert_inverse_trig_result(
            mathop, src_A, res_tensor, golden_tensor, format_variant
        )
        return

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
    ), "Assert against golden failed"

    if sfpu_iterations is not None:
        kept = res_tensor.flatten()[untouched]
        assert torch.equal(
            kept, src_A.flatten()[untouched].to(kept.dtype)
        ), f"elements past {sfpu_iterations} SFPU iterations changed"

    if mathop in INVERSE_TRIG_OPS:
        assert_inverse_trig_result(
            mathop, src_A, res_tensor, golden_tensor, format_variant
        )

    if mathop == MathOperation.Hardmish:
        # The suite tolerance passes a Float16_b result that was not rounded to nearest-even on the
        # store; the kernel matches the golden bit for bit.
        assert torch.equal(
            res_tensor, golden_tensor
        ), "hardmish is not bit-exact against the golden"

    if mathop == MathOperation.Heaviside:
        # Three exact outputs, so nothing short of equality is a pass.
        mismatch = res_tensor.to(torch.float32) != golden_tensor.to(torch.float32)
        assert not bool(
            mismatch.any()
        ), f"heaviside differs from its bit-level model in {int(mismatch.sum())} lanes"

    if power_iterative_exponent is not None:
        # The model multiplies in the kernel's order, so the bit patterns must agree, zero sign included.
        res_bits = res_tensor.to(torch.float32).contiguous().view(torch.int32)
        golden_bits = golden_tensor.to(torch.float32).contiguous().view(torch.int32)
        mismatch = res_bits != golden_bits
        assert not bool(
            mismatch.any()
        ), f"power_iterative differs from its model in {int(mismatch.sum())} lanes"
    if zero_comp_edges:
        # Two exact outputs, so nothing short of equality is a pass.
        mismatch = res_tensor.to(torch.float32) != golden_tensor.to(torch.float32)
        assert not bool(
            mismatch.any()
        ), f"{mathop.name} differs from its bit-level model in {int(mismatch.sum())} lanes"

    if mathop in FLOAT_CLASS_PREDICATES:
        # Two exact outputs, so nothing short of equality is a pass.
        mismatch = res_tensor.to(torch.float32) != golden_tensor.to(torch.float32)
        assert not bool(
            mismatch.any()
        ), f"{mathop.name} differs from torch in {int(mismatch.sum())} lanes"

    if mathop in LOG_OPS:
        # The special inputs must match exactly: -inf for zeros, +inf for +inf, NaN for negatives
        # and NaN, and the finite value for the smallest normal binade.
        values = _log_special_values(src_A.dtype)
        n = len(values)
        got = res_tensor.flatten()[:n].to(torch.float32)
        want = golden_tensor.flatten()[:n].to(torch.float32)
        same = (got == want) | (torch.isnan(got) & torch.isnan(want))
        if mathop == MathOperation.Log10:
            # log10's scale multiply rounds once more, so finite lanes may be one ULP off.
            ulp = torch.nextafter(want.abs(), torch.tensor(math.inf)) - want.abs()
            same |= torch.isfinite(want) & ((got - want).abs() <= ulp)
        assert bool(
            same.all()
        ), f"{mathop} special inputs {[values[i] for i in torch.nonzero(~same).flatten().tolist()]}: got {got[~same].tolist()}, want {want[~same].tolist()}"

    if mathop == MathOperation.Tan:
        # The suite tolerance passes a tangent whose polynomial coefficients are bound in the
        # wrong order; the kernel itself stays within one output step of the golden.
        golden = golden_tensor.to(torch.float64)
        assert torch.all(
            torch.isclose(
                res_tensor.to(torch.float64),
                golden,
                rtol=TAN_RTOL[formats.output_format],
                atol=0.0,
            )
        ), "tan is more than two output steps from the golden"

    if mathop in (MathOperation.Erf, MathOperation.Erfc):
        err = (
            (res_tensor.to(torch.float64) - golden_tensor.to(torch.float64))
            .abs()
            .max()
            .item()
        )
        assert err <= _erf_erfc_atol(
            mathop, approx_mode, formats
        ), f"{mathop.name} is {err} from the golden"

    if mathop in ERF_ERFC_SPECIAL_VALUES:
        values = ERF_ERFC_SPECIAL_VALUES[mathop]
        n = len(values)
        got = res_tensor.flatten()[:n].to(torch.float64)
        want = golden_tensor.flatten()[:n].to(torch.float64)
        bad = ~((got - want).abs() <= _erf_erfc_atol(mathop, approx_mode, formats))
        assert not bool(
            bad.any()
        ), f"{mathop.name} special inputs {[values[i] for i in torch.nonzero(bad).flatten().tolist()]}: got {got[bad].tolist()}, want {want[bad].tolist()}"
        if mathop == MathOperation.Erfc:
            # Every element, planted and random, so the bound sees the fit between the planted points.
            x = src_A.flatten().to(torch.float64)
            got = res_tensor.flatten().to(torch.float64)
            want = golden_tensor.flatten().to(torch.float64)
            tail = (x > ERFC_SPLIT) & (x <= ERFC_CLAMP)
            rtol = torch.where(
                x <= ERFC_TAIL_NEAR_END, ERFC_TAIL_RTOL_NEAR, ERFC_TAIL_RTOL
            )
            off = (got - want).abs() > rtol * want.abs()
            bad = tail & off
            if formats.output_format == DataFormat.Float32:
                poly = x.abs() <= ERFC_SPLIT
                bad |= poly & ((got - want).abs() > ERFC_POLY_ATOL_FP32)
            assert not bool(
                bad.any()
            ), f"Erfc inputs {x[bad].tolist()}: got {got[bad].tolist()}, want {want[bad].tolist()}"

    if mathop == MathOperation.Digamma:
        values = _digamma_special_values(src_A.dtype)
        n = len(values)
        x = torch.tensor(values, dtype=torch.float64)
        got = res_tensor.flatten()[:n].to(torch.float64)
        want = golden_tensor.flatten()[:n].to(torch.float64)
        lo, hi = DIGAMMA_RTOL[formats.output_format]
        if _inp_float32(mathop, formats):
            hi = lo
        rtol = torch.where(x > DIGAMMA_SERIES_SWITCH, hi, lo)
        ok = (
            (got == want)
            | (got.isnan() & want.isnan())
            | (want.isfinite() & ((got - want).abs() <= rtol * want.abs()))
        )
        assert bool(
            ok.all()
        ), f"Digamma inputs {x[~ok].tolist()}: got {got[~ok].tolist()}, want {want[~ok].tolist()}"
        if formats.output_format in DIGAMMA_MAX_ULP:
            dtype = ulp_dtype(formats.output_format)
            worst = int(
                ulp_distance(golden_tensor.to(dtype), res_tensor.to(dtype)).max()
            )
            budget = DIGAMMA_MAX_ULP[formats.output_format]
            assert (
                worst <= budget
            ), f"digamma is {worst} ULP from the golden (budget {budget})"

    if mathop == MathOperation.Erfinv and formats.output_format in ERFINV_MAX_ULP:
        budget = ERFINV_MAX_ULP[formats.output_format]
        dtype = ulp_dtype(formats.output_format)
        worst = int(ulp_distance(golden_tensor.to(dtype), res_tensor.to(dtype)).max())
        assert (
            worst <= budget
        ), f"erfinv is {worst} ULP from the golden (budget {budget})"

    if mathop == MathOperation.Mish:
        values = _mish_large_negatives(src_A.dtype)
        got = res_tensor.flatten()[: len(values)].to(torch.float32)
        assert bool(
            (got == 0).all()
        ), f"mish of large negative inputs {list(values)} is {got.tolist()}, not 0"
        if approx_mode == ApproximationMode.No:
            dtype = ulp_dtype(formats.output_format)
            worst = int(
                ulp_distance(golden_tensor.to(dtype), res_tensor.to(dtype)).max()
            )
            budget = MISH_ACCURATE_MAX_ULP[formats.output_format]
            assert (
                worst <= budget
            ), f"accurate mish is {worst} ULP from the golden (budget {budget})"

    if mathop == MathOperation.Tanhshrink:
        dtype = ulp_dtype(formats.output_format)
        worst = int(ulp_distance(golden_tensor.to(dtype), res_tensor.to(dtype)).max())
        budget = TANHSHRINK_MAX_ULP[formats.output_format]
        assert (
            worst <= budget
        ), f"tanhshrink is {worst} ULP from the golden (budget {budget})"

    if mathop == MathOperation.Cumprod and formats.output_format in CUMPROD_MAX_ULP:
        dtype = ulp_dtype(formats.output_format)
        worst = int(ulp_distance(golden_tensor.to(dtype), res_tensor.to(dtype)).max())
        budget = CUMPROD_MAX_ULP[formats.output_format]
        assert (
            worst <= budget
        ), f"cumprod is {worst} ULP from the golden (budget {budget})"

    if mathop == MathOperation.Softplus and softplus_params is None:
        # atol 0.05 lets a flush to 0 through. Require t < -5 to stay positive
        # where the output format's golden is still positive (Float16 underflows below ~-16).
        tail = src_A.to(torch.float32) < -5.0
        if formats.output_format == DataFormat.Float32:
            n = len(SOFTPLUS_FP32_FTZ_INPUTS)
            got = res_tensor.flatten()[:n].to(torch.float32)
            if sfpu_iterations is not None:
                got = got[~untouched[:n]]
            assert bool(
                (got == 0).all()
            ), f"softplus of {list(SOFTPLUS_FP32_FTZ_INPUTS)} is {got.tolist()}, not 0"
            tail.view(-1)[:n] = False
            worst = int(
                ulp_distance(
                    golden_tensor.flatten()[n:].to(torch.float32),
                    res_tensor.flatten()[n:].to(torch.float32),
                ).max()
            )
            assert (
                worst <= SOFTPLUS_FP32_MAX_ULP
            ), f"fp32 softplus is {worst} ULP from the golden (budget {SOFTPLUS_FP32_MAX_ULP})"
        assert bool(tail.any()), "softplus stimulus never reaches t < -5"
        kept = golden_tensor.to(torch.float32)[tail] > 0
        assert bool(kept.any()), "softplus golden is 0 across the whole negative tail"
        assert torch.all(
            res_tensor.to(torch.float32)[tail][kept] > 0
        ), "softplus flushed the negative tail to 0"

    if (
        mathop == MathOperation.Softplus
        and softplus_params is not None
        and formats.output_format == DataFormat.Float32
    ):
        # torch keeps subnormal goldens that the kernel flushes to 0: budget the normal ones.
        want = golden_tensor.flatten().to(torch.float32)
        normal = want.abs() >= torch.finfo(torch.float32).tiny
        worst = int(
            ulp_distance(
                want[normal], res_tensor.flatten().to(torch.float32)[normal]
            ).max()
        )
        assert (
            worst <= SOFTPLUS_FP32_MAX_ULP
        ), f"fp32 softplus with beta, threshold {softplus_params} is {worst} ULP from the golden (budget {SOFTPLUS_FP32_MAX_ULP})"


def _untouched_by_iterations(numel: int, sfpu_iterations: int) -> torch.Tensor:
    """Elements that *sfpu_iterations* SFPU steps per face leave alone. Step t covers face rows
    4 * (t // 2) to 4 * (t // 2) + 3, the even columns for even t and the odd ones for odd t.
    """
    face_offset = torch.arange(numel) % FACE_ELEMS
    row, col = face_offset // FACE_C_DIM, face_offset % FACE_C_DIM
    return 2 * (row // 4) + col % 2 >= sfpu_iterations


def _dest_depth_variants(mathop) -> List[QuasarSfpuVariant]:
    """Same-format routes of *mathop*: the resolved Unpack-to-Dest ones plus the FPU datacopy ones."""
    same_formats = [
        fmt
        for fmt in _float_formats_for_mathop(mathop)
        if fmt.input_format == fmt.output_format
    ]
    return [
        resolve_quasar_sfpu_variant(mathop, fmt, dest_acc)
        for fmt in same_formats
        for dest_acc in _dest_acc_for_mathop_formats(mathop, fmt)
    ] + quasar_sfpu_fpu_route_variants(same_formats)


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Abs, MathOperation.Square],
    format_variant=_dest_depth_variants,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(
        lambda format_variant, dest_sync: generate_dest_depth_input_dimensions(
            format_variant.dest_acc, dest_sync
        )
    ),
)
def test_eltwise_unary_sfpu_dest_depth_quasar(
    mathop,
    format_variant,
    dest_sync,
    input_dimensions,
):
    """4 and 8 full Dest sections per run through the FPU and unpack-to-Dest paths."""
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        dest_sync,
        format_variant=format_variant,
    )


@pytest.mark.quasar
@parametrize(
    mathop=MAIN_MATHOPS,
    formats=_float_formats_for_mathop,
    dest_acc=_main_dest_acc_for_mathop_formats,
    approx_mode=_approx_modes_for_mathop,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_quasar(
    mathop,
    formats,
    dest_acc,
    approx_mode,
    dest_sync,
    input_dimensions,
):
    """Main unary SFPU family: BH-intersection ops on float formats."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        input_dimensions,
        dest_sync,
    )


# Not multiples of four: sigmoid's one-, two- and three-pair tail groups, alone and after a full group; the odd
# counts also run silu's single-pair tail group and the one-row tail of the two-row bf16 softplus kernel, alone (1)
# and after full groups (3, 5, 7).
SFPU_TAIL_ITERATIONS = [1, 2, 3, 5, 6, 7]


@pytest.mark.quasar
@parametrize(
    mathop=[
        MathOperation.Sigmoid,
        MathOperation.Silu,
        MathOperation.Softplus,
    ],
    formats=_float_formats_for_mathop,
    dest_acc=_dest_acc_for_mathop_formats,
    sfpu_iterations=SFPU_TAIL_ITERATIONS,
    input_dimensions=runtime([[32, 32]]),
)
def test_eltwise_unary_sfpu_tail_iterations_quasar(
    mathop,
    formats,
    dest_acc,
    sfpu_iterations,
    input_dimensions,
):
    """Fewer SFPU iterations than a face holds: only the elements of the first *sfpu_iterations* steps change."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        sfpu_iterations=sfpu_iterations,
    )


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Sigmoid, MathOperation.Silu],
    formats=_float_formats_for_mathop,
    dest_acc=_dest_acc_for_mathop_formats,
    input_dimensions=runtime([[32, 32]]),
)
def test_eltwise_unary_sfpu_init_func_overload_quasar(
    mathop,
    formats,
    dest_acc,
    input_dimensions,
):
    """sigmoid and silu through the init-function overload of llk_math_eltwise_unary_sfpu_init.

    sigmoid_init is the init_func; the overload programs the SFPLOADMACRO sequence the kernels
    calculate_sigmoid / calculate_silu issue, which sigmoid_init does not. The kernel runs signbit's init
    first, which overwrites macro sequence 0 (and rewrites the macro control register), so the result does not
    depend on which test ran before: without the macro programming in the overload this fails.

    That holds for builds with SFPLOADMACRO enabled (SFPLOADMACRO_ENABLED). In builds where SFPLOADMACRO is
    disabled the macro init compiles out, so the ids pass with or without the overload's macro programming and
    only exercise the overload's call path.
    """
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        compute_api_kernels=True,
    )


@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    softplus_params=[(2.0, 1.0), (0.5, 4.0)],
    input_dimensions=runtime([[32, 32]]),
)
def test_eltwise_unary_sfpu_softplus_beta_quasar(
    formats, softplus_params, input_dimensions
):
    """beta != 1 and a non-default threshold: the bf16 kernel's general-beta path and the fp32 path."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        (
            DestAccumulation.Yes
            if formats.output_format == DataFormat.Float32
            else DestAccumulation.No
        ),
        MathOperation.Softplus,
        ApproximationMode.No,
        input_dimensions,
        softplus_params=softplus_params,
    )


# exp_tile and square_tile reach the kernels through calculate_exponential and calculate_square, which take the
# HW-implied Dest format. The sweeps above run the op types with an explicit layout, so this keeps those entries covered.
# Perf ids time these kernels, so the axes are the ones the perf sweep builds (test_perf_eltwise_unary_sfpu_quasar uses
# the same three helpers): every (format, Dest mode, approximation mode) a perf id times has a golden-checked run here.
@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Exp, MathOperation.Square],
    formats=_float_formats_for_mathop,
    dest_acc=_main_dest_acc_for_mathop_formats,
    approx_mode=_approx_modes_for_mathop,
)
def test_unary_compute_api_kernel_quasar(mathop, formats, dest_acc, approx_mode):
    """exp and square through the kernels exp_tile and square_tile call, on every format and Dest mode the perf ids time."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        [64, 64],
        compute_api_kernels=True,
    )


@pytest.mark.quasar
@parametrize(
    mathop=COMP_MATHOPS,
    formats=_comp_formats_for_mathop,
    dest_acc=_dest_acc_for_mathop_formats,
    approx_mode=_approx_modes_for_mathop,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_comp_quasar(
    mathop,
    formats,
    dest_acc,
    approx_mode,
    dest_sync,
    input_dimensions,
):
    """Integer-format compare-to-zero ops (QSR-only vs BH)."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        input_dimensions,
        dest_sync,
    )


@pytest.mark.quasar
@parametrize(
    mathop=INT32_MATHOPS,
    formats=_int32_formats_for_mathop,
    dest_acc=_dest_acc_for_mathop_formats,
    approx_mode=_approx_modes_for_mathop,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_int32_quasar(
    mathop,
    formats,
    dest_acc,
    approx_mode,
    dest_sync,
    input_dimensions,
):
    """Int32 unary max/min operations, which have no float-format route."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        input_dimensions,
        dest_sync,
    )


@pytest.mark.quasar
@parametrize(
    mathop=QSR_EXTRA_MATHOPS,
    formats=_float_formats_for_mathop,
    dest_acc=_dest_acc_for_mathop_formats,
    approx_mode=_approx_modes_for_mathop,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_qsr_extra_quasar(
    mathop,
    formats,
    dest_acc,
    approx_mode,
    dest_sync,
    input_dimensions,
):
    """Quasar-only ops that are in OP_CONFIGS but not in BH sfpu_unary_ops()."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        input_dimensions,
        dest_sync,
    )


# Unary max/min with negative scalars (the main sweep's 0.0 / 1000 never compare two negatives).
# Dest sync is pinned: the main sweep already crosses it.
UNARY_MAX_MIN_FLOAT_SCALARS = (-0.5, 1.5)
UNARY_MAX_MIN_INT32_SCALARS = (-1000, -1)


def _max_min_variants_for_mathop(mathop):
    return generate_quasar_sfpu_format_variants(
        mathop, formats_for_op(OP_CONFIG_BY_MATHOP[mathop])
    )


def _max_min_scalars_for_mathop(mathop):
    return list(
        UNARY_MAX_MIN_INT32_SCALARS
        if mathop in UNARY_MAX_MIN_INT32_OPS
        else UNARY_MAX_MIN_FLOAT_SCALARS
    )


def _max_min_sign_magnitude_modes(mathop):
    return [False, True] if mathop in UNARY_MAX_MIN_INT32_OPS else [False]


@pytest.mark.quasar
@parametrize(
    mathop=UNARY_MAX_MIN_OPS,
    format_variant=_max_min_variants_for_mathop,
    max_min_scalar=_max_min_scalars_for_mathop,
    max_min_sign_magnitude=_max_min_sign_magnitude_modes,
    input_dimensions=runtime([[64, 64]]),
)
def test_unary_max_min_scalar_quasar(
    mathop,
    format_variant,
    max_min_scalar,
    max_min_sign_magnitude,
    input_dimensions,
):
    """Unary max/min against a test-selected scalar, including negative scalars."""
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        max_min_scalar=max_min_scalar,
        max_min_sign_magnitude=max_min_sign_magnitude,
        format_variant=format_variant,
    )


# Two's-complement Int32 entry points of float ops: negative_tile_int32, relu_tile_int32,
# relu_min/relu_max_tile_int32 and clamp_tile_int32, plus the six comparison-to-zero ones
# ({eqz,nez,ltz,gtz,lez,gez}_tile_int32). The fuser and the comp sweep stage Int32 in L1 as
# sign-magnitude, so their two's-complement negative inputs and results are only reachable here.
# Each golden is an exact integer reference, so a wrong compare shows up as a wrong value rather
# than a tolerance miss.
_INT32_MAX = 2**31 - 1
_INT32_MIN = -(2**31)


@dataclass(frozen=True)
class Int32TwosComplementCase:
    """One Int32 run: the op, its stimuli, the kernel parameters and the exact reference."""

    name: str
    mathop: MathOperation
    values: tuple
    reference: object
    templates: tuple = ()
    # StimuliSpec clamps Int32 at INT_MIN + 1, so the runner writes INT_MIN after *values* in each face.
    plant_int_min: bool = False
    # Dest holds sign-magnitude words: the runner stages the stimuli and the reference as SMAG32. A planted
    # INT_MIN is then the word 0x80000000, sign-magnitude -0.
    sign_magnitude: bool = False

    def __str__(self) -> str:
        return self.name


def _int32_straddle(*centres: int) -> tuple:
    """Values straddling each centre, plus both ends of int32 (INT_MIN only via plant_int_min)."""
    offsets = (-1000, -100, -10, -2, -1, 0, 1, 2, 10, 100, 1000)
    candidates = [c + d for c in centres for d in offsets] + [-_INT32_MAX, _INT32_MAX]
    return tuple(sorted({v for v in candidates if -_INT32_MAX <= v <= _INT32_MAX}))


# The extremes are where the SFPU's subtracting signed compare overflows (operands 2**31 or more
# apart), which is what the Blackhole kernels split on the threshold's sign to avoid.
_RELU_MIN_INT32_THRESHOLDS = (-(_INT32_MAX - 1), -1000, -1, 0, 5, _INT32_MAX)
_RELU_MAX_INT32_THRESHOLDS = (-1000, 0, 5, 1000, _INT32_MAX)
# (min, max) pairs: both signs, a negative-only and a positive-only window, the full range and a
# reversed pair (min > max), where max(x, min) then min(., max) gives max everywhere.
_CLAMP_INT32_BOUNDS = (
    (-1000, 1000),
    (-100000, -5),
    (5, 100000),
    (-_INT32_MAX, _INT32_MAX),
    (10, -10),
)


# INT_MIN is the word a sign-magnitude reader takes for -0: nonzero and negative here.
_INT32_ZERO_COMP_REFERENCES = (
    ("eqz", MathOperation.EqualZero, lambda x: int(x == 0)),
    ("nez", MathOperation.NotEqualZero, lambda x: int(x != 0)),
    ("ltz", MathOperation.LessThanZero, lambda x: int(x < 0)),
    ("gtz", MathOperation.GreaterThanZero, lambda x: int(x > 0)),
    ("lez", MathOperation.LessThanEqualZero, lambda x: int(x <= 0)),
    ("gez", MathOperation.GreaterThanEqualZero, lambda x: int(x >= 0)),
)


def _int32_twos_complement_cases() -> List[Int32TwosComplementCase]:
    cases = [
        Int32TwosComplementCase(
            "neg",
            MathOperation.Neg,
            _int32_straddle(0, 123456789, -123456789),
            lambda x: -x,
        ),
        Int32TwosComplementCase(
            "relu",
            MathOperation.Relu,
            _int32_straddle(0, 1000000, -1000000),
            lambda x: max(x, 0),
        ),
    ]
    for t in _RELU_MIN_INT32_THRESHOLDS:
        cases.append(
            Int32TwosComplementCase(
                f"relu_min_{t}",
                MathOperation.ReluMin,
                _int32_straddle(t, 0),
                lambda x, t=t: max(x, t),
                (SFPU_RELU_MIN_INT_THRESHOLD(t),),
            )
        )
    for t in _RELU_MAX_INT32_THRESHOLDS:
        cases.append(
            Int32TwosComplementCase(
                f"relu_max_{t}",
                MathOperation.ReluMax,
                _int32_straddle(t, 0),
                lambda x, t=t: max(min(x, t), 0),
                (SFPU_RELU_MAX_INT_THRESHOLD(t),),
            )
        )
    for lo, hi in _CLAMP_INT32_BOUNDS:
        cases.append(
            Int32TwosComplementCase(
                f"clamp_{lo}_{hi}",
                MathOperation.Clamp,
                _int32_straddle(lo, hi, 0),
                lambda x, lo=lo, hi=hi: min(max(x, lo), hi),
                (SFPU_CLAMP_INT32_BOUNDS(lo, hi),),
            )
        )
    for name, mathop, reference in _INT32_ZERO_COMP_REFERENCES:
        cases.append(
            Int32TwosComplementCase(
                name,
                mathop,
                _int32_straddle(0),
                reference,
                plant_int_min=True,
            )
        )
    return cases


@pytest.mark.quasar
@parametrize(
    int32_case=_int32_twos_complement_cases(),
    input_dimensions=runtime([[64, 64]]),
)
def test_eltwise_unary_sfpu_int32_twos_complement_quasar(int32_case, input_dimensions):
    """The *_tile_int32 entry points of float ops on two's-complement Int32 of both signs."""
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    run_eltwise_unary_sfpu_quasar(
        formats,
        DestAccumulation.Yes,
        int32_case.mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        int32_case=int32_case,
    )


def float_edge_variants(mathop) -> List[QuasarSfpuVariant]:
    """
    Routes of *mathop* on which the input bits reach Dest without a narrowing unpack: Unpack-to-Dest
    at the input's own width (16-bit and 32-bit Dest), and the FPU datacopy into a 32-bit Dest.
    """
    return [
        variant
        for variant in generate_quasar_sfpu_format_variants(
            mathop, SFPU_UNARY_FORMATS, full_format_route_sweep=True
        )
        if variant.uses_fpu or variant.unpack_dst == variant.formats.input_format
    ]


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Heaviside],
    format_variant=float_edge_variants(MathOperation.Heaviside),
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_heaviside_edges_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """Heaviside, bit-exact, on both zeros, denormals, infinities and NaN of either sign.

    See prepare_heaviside_inputs for the stimulus and heaviside_expected for the model.
    """
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
    )


@pytest.mark.quasar
@parametrize(
    mathop=list(FLOAT_CLASS_PREDICATES),
    format_variant=float_edge_variants,
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_float_class_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """isinf, isposinf, isneginf, isnan and isfinite, exact, on the bits either side of each bound.

    See prepare_float_class_inputs for the stimulus. One and four tiles: the kernel steps Dest from
    its predicated store, so a missed step shows as rows shifted in every later face and tile.
    """
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
    )


def _power_iterative_variants() -> List[QuasarSfpuVariant]:
    """Same-format Unpack-to-Dest routes: Float16_b through a 16-bit Dest, Float32 through a 32-bit one."""
    return [
        resolve_quasar_sfpu_variant(
            MathOperation.UnaryPowerIterative,
            InputOutputFormat(fmt, fmt),
            dest_acc,
        )
        for fmt, dest_acc in (
            (DataFormat.Float16_b, DestAccumulation.No),
            (DataFormat.Float32, DestAccumulation.Yes),
        )
    ]


@pytest.mark.quasar
@parametrize(
    format_variant=_power_iterative_variants(),
    exponent=POWER_ITERATIVE_EXPONENTS,
    runtime_exponent=[False, True],
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_power_iterative_quasar(
    format_variant,
    exponent,
    runtime_exponent,
    input_dimensions,
):
    """power_iterative, bit-exact against power_iterative_expected, for constant and runtime
    exponents on both Dest widths."""
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        MathOperation.UnaryPowerIterative,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
        power_iterative_exponent=exponent,
        power_iterative_runtime=runtime_exponent,
    )


@pytest.mark.quasar
@parametrize(
    mathop=COMP_OPS,
    format_variant=float_edge_variants,
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_zero_comp_edges_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """The six comparisons to zero, exact, on both zeros, denormals, infinities and NaNs of either sign.

    See prepare_zero_comp_edge_inputs for the stimulus and zero_comp_expected for the model.
    """
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
        zero_comp_edges=True,
    )


@pytest.mark.quasar
@parametrize(
    mathop=list(INVERSE_TRIG_OPS),
    format_variant=float_edge_variants,
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_inverse_trig_edges_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """atan, asin and acos on signed zeros, infinities and NaNs, +/-1, the reduction boundaries
    and out-of-domain inputs, with an even grid over the domain around them.

    See prepare_inverse_trig_edge_inputs for the stimulus and assert_inverse_trig_result for the
    bound. The 16-bit Dest route rounds the fp32 body's result once; the 32-bit Dest routes are
    its controls.
    """
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
        inverse_trig_edges=True,
    )


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Sigmoid, MathOperation.Silu],
    format_variant=float_edge_variants,
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_sigmoid_edges_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """sigmoid and silu on zeros of both signs, infinities, NaNs of either sign and the exp overflow range.

    See prepare_sigmoid_edge_inputs for the stimulus and assert_sigmoid_edge_result for the bound.
    """
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
        sigmoid_edges=True,
    )


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Signbit],
    format_variant=signbit_fpu_route_variants(),
    input_dimensions=runtime(list(TENSOR_DIMS[:1])),
)
def test_eltwise_unary_sfpu_signbit_fpu_route_quasar(
    mathop,
    format_variant,
    input_dimensions,
):
    """Signbit through the FPU datacopy routes the resolver never picks.

    They only check the datacopy keeps the sign bit, so they run at one dest-sync / size
    point instead of the full matrix. See signbit_fpu_route_variants."""
    run_eltwise_unary_sfpu_quasar(
        format_variant.formats,
        format_variant.dest_acc,
        mathop,
        ApproximationMode.No,
        input_dimensions,
        DestSync.Half,
        format_variant=format_variant,
    )


# ---------------------------------------------------------------------------
# Cumsum layout / face-boundary detector.
#
# The random sweep above proves cumsum against the heavyweight golden. This case proves the two
# properties that golden cannot name on its own, against an oracle that is exact rather
# than tolerance-bounded:
#   1. the kernel addresses Dest as the TILE-layout tile `copy_tile` puts there, not as an
#      untilized row-major buffer, and
#   2. the running total crosses the face-pair boundary (tile row 15 -> 16) intact.
# Pinned to a 16-bit float format on purpose: a Float32 input would be written straight
# to Dest by UNPACR_DEST, bypassing the SrcA -> A2D datacopy that is `copy_tile`.
# ---------------------------------------------------------------------------
CUMSUM_DETECTOR_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
]

# The tile row the accumulation chain crosses from face pair 0/1 into face pair 2/3.
CUMSUM_FACE_BOUNDARY_ROW = MAX_FACE_R_DIM


def _cumsum_detector_stimulus() -> torch.Tensor:
    """
    A one-tile stimulus of small integers that pins every axis the kernel could get wrong.

    ``in(r, c) = 1 + (c % 2) + 3 * (r % 2)`` — values 1, 2, 4, 5:
      - it varies with ``r``, so the tilized L1 tile differs element-for-element from the
        row-major one the rest of this suite writes; an untilized-Dest kernel reads the
        wrong rows and cannot produce the expected column sums;
      - it varies with ``c``'s parity, so the even-column and odd-column halves of each
        SFPLOAD carry different data and a swapped parity shows up immediately;
      - every partial sum is an integer <= 112, so every comparison against the oracle is
        exact in Float16, Float16_b and Float32 alike.
    """
    rows = torch.arange(DEFAULT_TILE_R_DIM).unsqueeze(1)
    cols = torch.arange(DEFAULT_TILE_C_DIM).unsqueeze(0)
    return (1 + (cols % 2) + 3 * (rows % 2)).to(torch.float32)


CUMSUM_FLAT_NAMES = ("formats", "dest_acc")
CUMSUM_COMBINATIONS = [
    (fmt, dest_acc)
    for fmt in CUMSUM_DETECTOR_FORMATS
    for dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
]


@pytest.mark.quasar
@parametrize(**flat_axes(CUMSUM_FLAT_NAMES, CUMSUM_COMBINATIONS))
def test_cumsum_tilized_dest_quasar(formats, dest_acc):
    """
    Deterministic proof that Quasar cumsum walks the tilized Dest layout and carries its
    running total across the face-pair boundary.

    The stimulus reaches Dest exactly as TTNN delivers it: a Layout::TILE tile in L1,
    unpacked to SrcA and datacopied into Dest by A2D — the LLK decomposition of
    `copy_tile`. The result is packed back in tile layout and untilized before comparison,
    so both the input and the output permutation are load-bearing: an untilized row-major
    reading of Dest cannot satisfy this oracle.
    """
    input_dimensions = [DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM]
    src_A = _cumsum_detector_stimulus().to(format_dict[formats.input_format])
    # src_B is unused by a unary op, but StimuliConfig requires an operand-B buffer.
    src_B = torch.zeros_like(src_A)

    # The oracle: column-wise prefix sum of the logical tile, accumulated in float32 the
    # way the SFPU accumulates in an FP32 LREG. Every value is a small exact integer, so
    # the Dest-format rounding the hardware applies on each store is a no-op here.
    logical_src_A = src_A.to(torch.float32)
    expected = torch.cumsum(logical_src_A, dim=0)

    # Layout::TILE in L1 — the discriminator. Feeding the row-major tensor instead would
    # make an untilized-Dest kernel pass.
    device_src_A = _tilized(src_A, input_dimensions, formats.input_format)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.Cumsum),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(UnpackerEngine.UnpA),
                DEST_SYNC(DestSync.Half),
                TYPECAST_FORMATS(),
            ],
            "runtimes": [
                TILE_COUNT(1),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                device_src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=1,
                tile_count_B=1,
                tile_count_res=1,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": False,
            "dest_acc": dest_acc,
        },
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, input_dimensions)
    result = res_tensor.to(torch.float32).reshape(
        DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM
    )

    # Row 0 must be the raw input: the carry bank was zeroed by first == true.
    assert torch.allclose(
        result[0], expected[0], rtol=0, atol=1e-3
    ), f"row 0 is not the input row — carry bank not zeroed: got {result[0].tolist()}"

    # The face-pair boundary, asserted on its own so a failure names the boundary instead
    # of showing a wall of mismatches. out(16) - out(15) == in(16) is exactly the statement
    # that the total through tile row 15 (face pair 0/1) reached tile row 16 (face pair 2/3).
    boundary = CUMSUM_FACE_BOUNDARY_ROW
    assert torch.allclose(
        result[boundary - 1], expected[boundary - 1], rtol=0, atol=1e-3
    ), (
        f"last row of the first face pair is wrong: got {result[boundary - 1].tolist()}, "
        f"expected {expected[boundary - 1].tolist()}"
    )
    assert torch.allclose(
        result[boundary] - result[boundary - 1],
        logical_src_A[boundary],
        rtol=0,
        atol=1e-3,
    ), (
        "cumulative total was not carried across the face-pair boundary "
        f"(tile row {boundary - 1} -> {boundary}): row {boundary} = "
        f"{result[boundary].tolist()}, row {boundary - 1} = {result[boundary - 1].tolist()}"
    )

    # Every logical tile row, which also rejects any chaining that skips or reorders rows.
    assert torch.allclose(
        result, expected, rtol=0, atol=1e-3
    ), f"cumsum mismatch:\ngot\n{result}\nexpected\n{expected}"


# hardshrink and threshold, exact: values on either side of the bound, and rows in which no lane,
# or every lane, is overwritten (both kernels step Dest from the second row's store).
_SFPI_ROW_ELEMS = 2 * FACE_C_DIM  # one sfpi row is two 16-lane Dest rows
_BODY_ELEMS = 2 * _SFPI_ROW_ELEMS
_BODIES_PER_FACE = MAX_FACE_R_DIM * FACE_C_DIM // _BODY_ELEMS


@dataclass(frozen=True)
class OverwriteOp:
    """An op that overwrites the lanes on one side of a bound: where they lie and what is stored."""

    bound: float
    overwritten: tuple  # (low, high) of values the kernel overwrites
    kept: tuple  # (low, high) of values it leaves alone
    expected: object  # float32 tensor -> float32 tensor


OVERWRITE_OPS = {
    MathOperation.Hardshrink: OverwriteOp(
        bound=HARDSHRINK_LAMBDA,
        overwritten=(-HARDSHRINK_LAMBDA, HARDSHRINK_LAMBDA),
        kept=(1.0, 4.0),
        expected=lambda x: torch.where(
            x.abs() > HARDSHRINK_LAMBDA, x, torch.zeros_like(x)
        ),
    ),
    MathOperation.Threshold: OverwriteOp(
        bound=THRESHOLD_T,
        overwritten=(-4.0, THRESHOLD_T),
        kept=(6.0, 20.0),
        expected=lambda x: torch.where(
            x > THRESHOLD_T, x, torch.full_like(x, THRESHOLD_V)
        ),
    ),
}


def _bound_neighbours(bound: float, dtype: torch.dtype) -> torch.Tensor:
    """+/-bound, the representable values next to each in *dtype*, both zeros and both infinities."""
    is_fp32 = dtype == torch.float32
    int_dtype = torch.int32 if is_fp32 else torch.int16
    at_bound = torch.tensor([bound, -bound], dtype=dtype).view(int_dtype)
    steps = torch.tensor([-1, 0, 1], dtype=int_dtype)
    near = (at_bound.unsqueeze(1) + steps).flatten().view(dtype)
    return torch.cat(
        [near, torch.tensor([0.0, -0.0, math.inf, -math.inf], dtype=dtype)]
    )


def prepare_overwrite_inputs(
    mathop: MathOperation, input_format: DataFormat, tile_count: int
) -> torch.Tensor:
    """Four two-row bodies per face (see ``bodies``), rotated by one body per face."""
    op = OVERWRITE_OPS[mathop]
    dtype = format_dict[input_format]

    def uniform(low, high, count):
        return low + (high - low) * torch.rand(count)

    def mixed(count):
        picks_kept = torch.rand(count) < 0.5
        return torch.where(
            picks_kept, uniform(*op.kept, count), uniform(*op.overwritten, count)
        )

    edges = _bound_neighbours(op.bound, dtype)
    faces = []
    for face in range(tile_count * MAX_NUM_FACES):
        bodies = [
            # Both rows mixed.
            mixed(_BODY_ELEMS),
            # A mixed row, then one in which no lane is overwritten.
            torch.cat([mixed(_SFPI_ROW_ELEMS), uniform(*op.kept, _SFPI_ROW_ELEMS)]),
            # A row in which no lane is overwritten, then one in which every lane is.
            torch.cat(
                [
                    uniform(*op.kept, _SFPI_ROW_ELEMS),
                    uniform(*op.overwritten, _SFPI_ROW_ELEMS),
                ]
            ),
            # Mixed, with the bound's neighbours planted in both rows below.
            mixed(_BODY_ELEMS),
        ]
        bodies = [body.to(dtype) for body in bodies]
        bodies[3][3 : 3 + edges.numel()] = edges
        bodies[3][_SFPI_ROW_ELEMS + 5 : _SFPI_ROW_ELEMS + 5 + edges.numel()] = edges
        shift = face % _BODIES_PER_FACE
        faces.extend(bodies[shift:] + bodies[:shift])
    return torch.cat(faces)


@pytest.mark.quasar
@parametrize(
    mathop=list(OVERWRITE_OPS),
    format_variant=lambda mathop: [
        variant
        for variant in generate_quasar_sfpu_format_variants(
            mathop, SFPU_UNARY_FORMATS, full_format_route_sweep=True
        )
        if variant.uses_fpu or variant.unpack_dst == variant.formats.input_format
    ],
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_sfpu_overwrite_quasar(mathop, format_variant, input_dimensions):
    """hardshrink and threshold, exact, on one and four tiles; see prepare_overwrite_inputs."""
    formats = format_variant.formats
    tile_count = (
        input_dimensions[0]
        * input_dimensions[1]
        // (DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM)
    )
    src_A = prepare_overwrite_inputs(mathop, formats.input_format, tile_count)
    src_B = torch.zeros_like(src_A)
    unpack_to_dest = format_variant.unpack_to_dest

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=mathop),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
                ),
                DEST_SYNC(DestSync.Half),
                TYPECAST_FORMATS(),
                *op_types_templates(),
            ],
            "runtimes": [
                TILE_COUNT(tile_count),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_count,
                tile_count_B=tile_count,
                tile_count_res=tile_count,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": unpack_to_dest,
            "dest_acc": format_variant.dest_acc,
        },
    )
    format_variant.apply_formats(configuration.formats_config)

    res_from_L1 = configuration.run().result
    out_dtype = format_dict[formats.output_format]
    result = result_tensor(res_from_L1, formats.output_format).to(torch.float32)
    expected = (
        OVERWRITE_OPS[mathop]
        .expected(src_A.to(torch.float32))
        .to(out_dtype)
        .to(torch.float32)
    )

    wrong = (
        (result.view(torch.int32) != expected.view(torch.int32))
        .nonzero()
        .flatten()
        .tolist()
    )
    assert not wrong, (
        f"{mathop.name} differs in {len(wrong)} of {expected.numel()} words; first at flat index "
        f"{wrong[0]}: input {src_A[wrong[0]].item()}, got {result[wrong[0]].item()}, "
        f"expected {expected[wrong[0]].item()}"
    )


# tiled_prod, raw result words against a model of the chain. The fuser cases cover finite inputs
# within a tolerance; these add signed zeros, infinities, NaNs and overflow.
TILED_PROD_TILES = 4
TILED_PROD_LANES = 32  # 4 Dest rows x 8 column pairs
TILED_PROD_STEPS = 32  # 8 per face, faces 0-3
_TILE_ELEMS = MAX_NUM_FACES * MAX_FACE_R_DIM * FACE_C_DIM

# (lane, step, fp32 bits); tile t plants them 5 * t lanes further on. The low half of every
# pattern is zero, so the high half is the same value in Float16_b.
_TILED_PROD_SPECIALS = (
    (0, 0, 0x80000000),  # -0.0 as the first element
    (1, 0, 0x7F800000),  # +inf first, then inf * -0.0
    (1, 9, 0x80000000),
    (2, 0, 0x7FC00000),  # NaN of either sign first
    (3, 0, 0xFFC00000),
    (4, 5, 0xFF800000),  # -inf inside a face
    (5, 7, 0x00000000),  # zeros at a face's last step and inside a later face
    (5, 20, 0x80000000),
    (7, 2, 0x7F7F0000),  # two large values: the product overflows
    (7, 3, 0x7F7F0000),
    (8, 31, 0x7FC00000),  # NaN as the last element
    (9, 15, 0x80000000),  # -0.0 then +inf across the face 1 -> 2 boundary
    (9, 16, 0x7F800000),
)


def _tiled_prod_index(tile: int, lane: int, step: int) -> int:
    """
    Flat index, face by face, of the *step*-th element of SFPU *lane* (4 Dest rows x 8 column pairs).

    Per face a lane takes 8 steps: the even then the odd column of its pair, 4 rows down each time.
    """
    face, face_step = divmod(step, 8)
    lane_row, lane_col = divmod(lane, 8)
    row = 4 * (face_step // 2) + lane_row
    col = 2 * lane_col + (face_step & 1)
    return (
        tile * _TILE_ELEMS + face * MAX_FACE_R_DIM * FACE_C_DIM + row * FACE_C_DIM + col
    )


def _tiled_prod_stimulus(input_format: DataFormat) -> torch.Tensor:
    """Magnitudes in [0.8, 1.25) of either sign, so a product stays finite, plus the specials."""
    count = TILED_PROD_TILES * _TILE_ELEMS
    magnitude = 0.8 + 0.45 * torch.rand(count)
    sign = torch.where(torch.rand(count) < 0.5, -1.0, 1.0)
    values = (magnitude * sign).to(format_dict[input_format])
    is_fp32 = input_format == DataFormat.Float32
    bits = values.view(torch.int32 if is_fp32 else torch.int16)
    width = 32 if is_fp32 else 16
    for tile in range(TILED_PROD_TILES):
        for lane, step, pattern in _TILED_PROD_SPECIALS:
            word = pattern if is_fp32 else pattern >> 16
            signed = word - (1 << width) if word >> (width - 1) else word
            index = _tiled_prod_index(tile, (lane + 5 * tile) % TILED_PROD_LANES, step)
            bits[index] = signed
    return values


def tiled_prod_variants() -> List[QuasarSfpuVariant]:
    """Same-format routes: Unpack-to-Dest into a 16-bit and a 32-bit Dest, and the FPU datacopy."""
    return [
        variant
        for variant in generate_quasar_sfpu_format_variants(
            MathOperation.TiledProd,
            [
                fmt
                for fmt in SFPU_UNARY_FORMATS
                if fmt.input_format == fmt.output_format
            ],
            full_format_route_sweep=True,
        )
        if variant.uses_fpu or variant.unpack_dst == variant.formats.input_format
    ]


def _tiled_prod_expected(src: torch.Tensor, variant: QuasarSfpuVariant) -> torch.Tensor:
    """
    Per lane: product = 1.0, then product *= element, stored in place, carried in fp32.

    As on ttsim, a zero product is +0.0 and a NaN product is the positive quiet NaN. A store to a
    16-bit Dest truncates; a Float16_b pack from a 32-bit Dest rounds to nearest even.
    """
    values = src.to(torch.float32).numpy().copy()
    out = values.copy()
    narrow = variant.sfpu_dst != DataFormat.Float32
    with np.errstate(all="ignore"):
        for tile in range(TILED_PROD_TILES):
            for lane in range(TILED_PROD_LANES):
                product = np.float32(1.0)
                for step in range(TILED_PROD_STEPS):
                    index = _tiled_prod_index(tile, lane, step)
                    product = np.float32(product * values[index])
                    if np.isnan(product):
                        product = np.float32(np.nan)
                    elif product == 0:
                        product = np.float32(0.0)
                    out[index] = product
    out_bits = out.view(np.uint32)
    if narrow:
        out_bits &= np.uint32(0xFFFF0000)
    elif variant.formats.output_format != DataFormat.Float32:
        tie_to_even = (out_bits & np.uint32(0x1FFFF)) == np.uint32(0x8000)
        out_bits += np.uint32(0x8000)
        out_bits[tie_to_even] -= np.uint32(0x8000)
        out_bits &= np.uint32(0xFFFF0000)
    return torch.from_numpy(out.view(np.int32).copy())


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.TiledProd],
    format_variant=tiled_prod_variants(),
)
def test_tiled_prod_bit_exact_quasar(mathop, format_variant):
    """tiled_prod, bit-exact, on four tiles; each tile also guards the one before it."""
    formats = format_variant.formats
    src_A = _tiled_prod_stimulus(formats.input_format)
    src_B = torch.zeros_like(src_A)
    unpack_to_dest = format_variant.unpack_to_dest

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=mathop),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
                ),
                DEST_SYNC(DestSync.Half),
                TYPECAST_FORMATS(),
            ],
            "runtimes": [
                TILE_COUNT(TILED_PROD_TILES),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=TILED_PROD_TILES,
                tile_count_B=TILED_PROD_TILES,
                tile_count_res=TILED_PROD_TILES,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": unpack_to_dest,
            "dest_acc": format_variant.dest_acc,
        },
    )
    format_variant.apply_formats(configuration.formats_config)

    res_from_L1 = configuration.run().result
    result = result_tensor(res_from_L1, formats.output_format).to(torch.float32)
    got = result.view(torch.int32)
    expected = _tiled_prod_expected(src_A, format_variant)

    wrong = (got != expected).nonzero().flatten().tolist()
    assert not wrong, (
        f"tiled_prod differs from the model in {len(wrong)} words; first at flat index {wrong[0]}: "
        f"got {got[wrong[0]].item() & 0xFFFFFFFF:#010x}, expected {expected[wrong[0]].item() & 0xFFFFFFFF:#010x}"
    )


# reshuffle_rows: needs an L1 row mask (written to buffer_B) and (input, accumulator) tile pairs,
# so it has its own stimulus and oracle instead of joining the random sweep.
# A mask entry of 32 or more skips its row.
RESHUFFLE_NO_DESTINATION = 255


def _reshuffle_mixed_mask() -> List[int]:
    """Seeded mix of repeated targets and skipped rows."""
    gen = torch.Generator().manual_seed(1234)
    targets = torch.randint(0, DEFAULT_TILE_R_DIM, (DEFAULT_TILE_R_DIM,), generator=gen)
    skipped = torch.rand(DEFAULT_TILE_R_DIM, generator=gen) < 0.25  # skip rate
    return [
        RESHUFFLE_NO_DESTINATION if skip else int(target)
        for target, skip in zip(targets.tolist(), skipped.tolist())
    ]


# Many-to-one masks hit the Dest store -> reload hazard; reverse crosses the face-pair boundary.
RESHUFFLE_MASKS = {
    "identity": list(range(DEFAULT_TILE_R_DIM)),
    "reverse": [DEFAULT_TILE_R_DIM - 1 - i for i in range(DEFAULT_TILE_R_DIM)],
    "all_skip": [RESHUFFLE_NO_DESTINATION] * DEFAULT_TILE_R_DIM,
    "halves_to_boundary": [
        MAX_FACE_R_DIM if i < MAX_FACE_R_DIM else MAX_FACE_R_DIM - 1
        for i in range(DEFAULT_TILE_R_DIM)
    ],
    "all_to_last": [DEFAULT_TILE_R_DIM - 1] * DEFAULT_TILE_R_DIM,
    "mixed": _reshuffle_mixed_mask(),
    # Every target >= 32 must be skipped, not just 255 (32 would alias row 16, 48+ the next tile).
    "out_of_range": [
        [32, 47, 48, 254, 64, 100, 128, 200][(i // 2) % 8] if i % 2 else i
        for i in range(DEFAULT_TILE_R_DIM)
    ],
}

# Two pairs, so the second runs at a non-zero Dest index.
RESHUFFLE_DIMS = [64, 64]


def reshuffle_rows_golden(
    variant: QuasarSfpuVariant, mask: List[int], device_src_A: torch.Tensor
) -> torch.Tensor:
    """The heavyweight golden of reshuffle_rows on the tiles the device gets,
    in their tile order. The Simplified model is bit for bit the Granular one
    and about 10 times faster."""
    dest_format = _variant_dest_format(variant)
    formats = variant.formats
    return get_golden(
        SfpuSpec(ReshuffleRows(tuple(mask)), unpack_to_dest=variant.unpack_to_dest),
        QUASAR,
    ).run(
        device_src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        sfpu_model=SfpuModel.Simplified,
    )


def _reshuffle_stimulus(dimensions) -> torch.Tensor:
    """Half-integers in [-2, 2]: every partial sum is exact in all formats, so the check is bit-exact."""
    return torch.randint(-4, 5, tuple(dimensions)).to(torch.float32) / 2


def _reshuffle_mask_buffer(mask: List[int]) -> torch.Tensor:
    """One UInt8 tile whose first 32 bytes are the mask; the rest is the skip sentinel."""
    buffer = torch.full(
        (DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM,),
        RESHUFFLE_NO_DESTINATION,
        dtype=torch.int32,
    )
    buffer[: len(mask)] = torch.tensor(mask, dtype=torch.int32)
    return buffer


@pytest.mark.quasar
@parametrize(
    reshuffle_variant_mask=[
        (variant, runtime(mask_name))
        for variant in generate_quasar_sfpu_format_variants(
            MathOperation.ReshuffleRows, SFPU_UNARY_FORMATS
        )
        for mask_name in RESHUFFLE_MASKS
    ],
)
def test_reshuffle_rows_quasar(reshuffle_variant_mask):
    """Accumulators must match exactly and input tiles must come back unchanged."""
    format_variant, mask_name = reshuffle_variant_mask[0]
    formats = format_variant.formats
    dest_acc = format_variant.dest_acc
    mask = RESHUFFLE_MASKS[mask_name]
    input_dimensions = RESHUFFLE_DIMS

    src_A = _reshuffle_stimulus(input_dimensions).to(format_dict[formats.input_format])
    tile_cnt = (input_dimensions[0] // DEFAULT_TILE_R_DIM) * (
        input_dimensions[1] // DEFAULT_TILE_C_DIM
    )

    device_src_A = _tilized(src_A, input_dimensions, formats.input_format)
    expected = reshuffle_rows_golden(format_variant, mask, device_src_A)
    expected = untilize_block(expected, formats.output_format, input_dimensions)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.ReshuffleRows),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest
                    if format_variant.unpack_to_dest
                    else UnpackerEngine.UnpA
                ),
                DEST_SYNC(DestSync.Half),
                TYPECAST_FORMATS(),
            ],
            "runtimes": [
                TILE_COUNT(tile_cnt),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                device_src_A,
                formats.input_format,
                _reshuffle_mask_buffer(mask),
                DataFormat.UInt8,
                formats.output_format,
                tile_count_A=tile_cnt,
                tile_count_B=1,
                tile_count_res=tile_cnt,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": format_variant.unpack_to_dest,
            "dest_acc": dest_acc,
        },
    )

    format_variant.apply_formats(configuration.formats_config)

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, input_dimensions)

    result = res_tensor.to(torch.float32).reshape(input_dimensions)
    expected = expected.to(torch.float32).reshape(input_dimensions)
    mismatched_rows = sorted(
        {int(r) for r in (result != expected).nonzero()[:, 0].tolist()}
    )
    assert torch.equal(result, expected), (
        f"reshuffle_rows mismatch for mask {mask_name} {mask}: logical rows "
        f"{mismatched_rows} differ\ngot\n{result}\nexpected\n{expected}"
    )


# ---------------------------------------------------------------------------
# Float32 -> UInt16 negative-clamp and rounding detector.
#
# The Typecast sweep above feeds this pair through _prepare_typecast_input, which sets
# lo = 0.0 whenever an endpoint is unsigned and rounds every value to a whole number. So
# the sweep only ever supplies non-negative integers.

# The sweep cannot simply be widened, because TypecastGolden models float -> int with
# torch.trunc (it says so: whole-number stimuli make trunc == round). Fractional stimuli
# would make the golden disagree with correct hardware. This test therefore carries its
# own exact oracle instead, like test_cumsum_tilized_dest_quasar above.
#

# (input fp32, expected uint16) pairs, grouped by the kernel property each one pins.
_TYPECAST_NEGATIVE_CASES = (
    (-0.5, 0),
    (-2.5, 0),
    (-65535.0, 0),
)

# Just past an even .5 tie. SFPCAST keeps 8 fraction bits and rounds these to the even
# integer; a full-float nearest-even convert rounds them up.
_TYPECAST_FRACTIONAL_CASES = (
    (0.25, 0),
    (1.75, 2),
    (100.6, 101),
    (2.503, 3),
    (10.501, 11),
    (0.50000006, 1),
)

# The discriminator: these separate round-nearest-even from round-half-away-from-zero
# (which would give 1, 2, 3, 4, 5, 101, 102) and from truncation (0, 1, 2, 3, 4, 100, 101).
_TYPECAST_TIE_CASES = (
    (0.5, 0),
    (3.5, 4),
    (100.5, 100),
)

_TYPECAST_EXACT_CASES = (
    (1.0, 1),
    (65535.0, 65535),
)

# Inputs beyond the UInt16 range saturate to 65535 rather than wrapping modulo 65536, matching
# TypecastGolden and ttnn.typecast, both of which clamp UInt16 results.
_TYPECAST_SATURATION_CASES = (
    (65535.5, 65535),
    (65537.0, 65535),
    (1000000000.0, 65535),
)

_TYPECAST_EDGE_GROUPS = (
    ("negative clamp", _TYPECAST_NEGATIVE_CASES),
    ("fractional rounding", _TYPECAST_FRACTIONAL_CASES),
    ("round-nearest-even ties", _TYPECAST_TIE_CASES),
    ("exact values", _TYPECAST_EXACT_CASES),
    ("upper saturation", _TYPECAST_SATURATION_CASES),
    (
        "non-finite and signed zero",
        ((float("inf"), 65535), (float("-inf"), 0), (-0.0, 0), (0.0, 0)),
    ),
)


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp32_to_uint16_edge_cases_quasar(dest_sync):
    """Float32 -> UInt16 clamps negatives to 0, rounds nearest-even, and saturates above 65535.

    The randomised sweep cannot see any of those. The case list is repeated across the tile so a
    lane-dependent clamp failure shows up; the shared runner keeps the count coprime with the
    face row.
    """
    _run_fp32_to_int_edge_case(
        dest_sync[0], DataFormat.UInt16, _TYPECAST_EDGE_GROUPS, "Float32 -> UInt16"
    )


# Float32 -> Int8. The randomised sweep stays inside [-127, 127] and is integer-only, so it never
# sees saturation, a .5 tie, or a fraction just past that tie. Sign-magnitude has no -128.
# The non-tie fractions are the ones SFPCAST (8 fraction bits) rounds the wrong way.
_INT8_EDGE_NEGATIVE = (
    (-0.5, 0),
    (-1.5, -2),
    (-200.0, -127),
)
_INT8_EDGE_PAST_TIE = (
    (2.503, 3),
    (10.501, 11),
    (0.50000006, 1),
    (126.500008, 127),
    (-2.503, -3),
    (-10.501, -11),
)
_INT8_EDGE_TIES = (
    (0.5, 0),
    (1.5, 2),
    (2.5, 2),
    (126.5, 126),
    (127.5, 127),  # nearest-even is 128, then saturation
    (-126.5, -126),
    (-127.5, -127),  # nearest-even is -128, then saturation
)
_INT8_EDGE_EXACT = (
    (1.0, 1),
    (-1.0, -1),
    (127.0, 127),
    (-127.0, -127),
)
_INT8_EDGE_SATURATION = (
    (128.0, 127),
    (200.0, 127),
    (-128.0, -127),
)


def _nonfinite_cases(most_negative, most_positive):
    """±Inf saturate. -0.0 is a distinct input; both zeros become integer 0."""
    return (
        (float("inf"), most_positive),
        (float("-inf"), most_negative),
        (-0.0, 0),
        (0.0, 0),
    )


_INT8_EDGE_GROUPS = (
    ("negative and fractional", _INT8_EDGE_NEGATIVE),
    ("fraction just past an even tie", _INT8_EDGE_PAST_TIE),
    ("round-nearest-even ties", _INT8_EDGE_TIES),
    ("exact values", _INT8_EDGE_EXACT),
    ("saturation", _INT8_EDGE_SATURATION),
    ("non-finite and signed zero", _nonfinite_cases(-127, 127)),
)

# The convert saturates.
_INT16_EDGE_GROUPS = (
    (
        "fraction just past an even tie",
        (
            (2.503, 3),
            (10.501, 11),
            (32766.502, 32767),
            (-2.503, -3),
            (-32766.502, -32767),
        ),
    ),
    ("round-nearest-even ties", ((0.5, 0), (2.5, 2))),
    (
        "saturation",
        (
            (32767.0, 32767),
            (32768.0, 32767),
            (40000.0, 32767),
            (-40000.0, -32767),
        ),
    ),
    ("non-finite and signed zero", _nonfinite_cases(-32767, 32767)),
)

# Int32 uses the int16 convert below 32767.5 and SFPCAST from there up. 2^31 saturates to 2^31-1.
# 32767.5 is the value that separates `< 32767.5` from `< 32768`: it must round to 32768.
_INT32_EDGE_GROUPS = (
    (
        "fraction just past an even tie",
        (
            (2.503, 3),
            (10.501, 11),
            (0.50000006, 1),
            (32766.502, 32767),
            (-2.503, -3),
            (-32766.502, -32767),
        ),
    ),
    ("round-nearest-even ties", ((2.5, 2),)),
    (
        "int16 convert boundary",
        (
            (32767.5, 32768),
            (-32767.75, -32768),
            (40000.5, 40000),
            (40001.5, 40002),
        ),
    ),
    ("above the 8-fraction-bit range", ((40000.0, 40000), (-40000.0, -40000))),
    ("exact values", ((1.0, 1),)),
    ("saturation", ((2147483648.0, 2147483647),)),
    ("non-finite and signed zero", _nonfinite_cases(-2147483647, 2147483647)),
)

_UINT8_EDGE_GROUPS = (
    (
        "fraction just past an even tie",
        ((2.503, 3), (10.501, 11), (0.50000006, 1)),
    ),
    ("negatives clamp to 0", ((-1.0, 0), (-2.503, 0))),
    ("round-nearest-even ties", ((0.5, 0), (2.5, 2))),
    ("exact values", ((1.0, 1), (255.0, 255))),
    ("saturation", ((256.0, 255), (300.0, 255))),
    ("non-finite and signed zero", _nonfinite_cases(0, 255)),
)


def _run_fp32_to_int_edge_case(
    dest_sync,
    out_format,
    groups,
    label,
    src_format=DataFormat.Float32,
    dest_acc=None,
):
    """Run one float -> integer edge tile. `groups` is (name, [(input, expected), ...]).

    The cases are repeated across the tile. The count stays coprime with the face row so each
    case lands on a different lane; a clamp that is wrong on only some lanes still shows up.
    `dest_acc` picks the route for a pair that resolves more than one; None expects a single route.
    """
    cases = tuple(case for _, group in groups for case in group)
    assert (
        math.gcd(len(cases), FACE_C_DIM) == 1
    ), f"{label} has {len(cases)} cases; keep the count coprime with the face row"

    formats = InputOutputFormat(src_format, out_format)
    variants = generate_quasar_sfpu_format_variants(MathOperation.Typecast, [formats])
    if dest_acc is not None:
        variants = [v for v in variants if v.dest_acc == dest_acc]
    assert (
        len(variants) == 1
    ), f"expected exactly one {label} Quasar variant, got {len(variants)}: {variants}"
    variant = variants[0]

    element_count = DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM
    repeats = math.ceil(element_count / len(cases))
    inputs = [value for value, _ in cases] * repeats
    expected_values = [result for _, result in cases] * repeats
    src_dtype = torch.bfloat16 if src_format == DataFormat.Float16_b else torch.float32
    src_A = torch.tensor(inputs[:element_count], dtype=src_dtype)
    expected_flat = torch.tensor(expected_values[:element_count], dtype=torch.int64)
    src_B = torch.zeros_like(src_A)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.Typecast),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest
                    if variant.unpack_to_dest
                    else UnpackerEngine.UnpA
                ),
                DEST_SYNC(dest_sync),
                TYPECAST_FORMATS(
                    input_format=variant.sfpu_src,
                    output_format=variant.sfpu_dst,
                ),
            ],
            "runtimes": [
                TILE_COUNT(1),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=1,
                tile_count_B=1,
                tile_count_res=1,
                num_faces=MAX_NUM_FACES,
                # Int32 is two's complement on Quasar; Int8/Int16 stay sign-magnitude.
                twos_complement=out_format == DataFormat.Int32,
            ),
            "unpack_to_dest": variant.unpack_to_dest,
            "dest_acc": variant.dest_acc,
        },
    )

    variant.apply_formats(configuration.formats_config)

    result = torch.tensor(configuration.run().result, dtype=torch.int64)
    assert (
        result.numel() == expected_flat.numel()
    ), f"{label}: result has {result.numel()} elements, expected {expected_flat.numel()}"

    period = len(cases)
    case_index = 0
    for group_name, group in groups:
        for value, want in group:
            got = result[case_index::period]
            mismatched = (got != want).nonzero().flatten()
            assert mismatched.numel() == 0, (
                f"{label} {group_name}: input {value} should convert to {want}, got "
                f"{got[mismatched[:8]].tolist()} at {mismatched.numel()} of "
                f"{got.numel()} tile positions"
            )
            case_index += 1

    assert torch.equal(result, expected_flat), (
        f"{label} mismatch:\n"
        f"got      {result[:32].tolist()}\n"
        f"expected {expected_flat[:32].tolist()}"
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp32_to_int8_edge_cases_quasar(dest_sync):
    """Float32 -> Int8 saturates to [-127, 127] and rounds the full float nearest-even."""
    _run_fp32_to_int_edge_case(
        dest_sync[0], DataFormat.Int8, _INT8_EDGE_GROUPS, "Float32 -> Int8"
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp32_to_int16_edge_cases_quasar(dest_sync):
    """Float32 -> Int16 rounds the full float and saturates."""
    _run_fp32_to_int_edge_case(
        dest_sync[0], DataFormat.Int16, _INT16_EDGE_GROUPS, "Float32 -> Int16"
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp32_to_int32_edge_cases_quasar(dest_sync):
    """Float32 -> Int32 rounds fractions below 32767.5 that SFPCAST alone gets wrong."""
    _run_fp32_to_int_edge_case(
        dest_sync[0], DataFormat.Int32, _INT32_EDGE_GROUPS, "Float32 -> Int32"
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp32_to_uint8_edge_cases_quasar(dest_sync):
    """Float32 -> UInt8 clamps negatives to 0, rounds the full float, and saturates at 255."""
    _run_fp32_to_int_edge_case(
        dest_sync[0], DataFormat.UInt8, _UINT8_EDGE_GROUPS, "Float32 -> UInt8"
    )


# Float16_b has at most 8 significant bits, so these bf16-exact values are the direct convert.
# The sweep rounds integer endpoints, so it never sees a tie, a fraction, or saturation here.
_FP16B_INT8_EDGE_GROUPS = (
    (
        "bf16-exact",
        (
            (0.5, 0),
            (2.5, 2),
            (126.5, 126),
            (127.5, 127),  # nearest-even is 128, then saturation
            (-1.5, -2),
            (300.0, 127),
            (float("inf"), 127),
            (float("-inf"), -127),
            (-0.0, 0),
        ),
    ),
)
_FP16B_UINT8_EDGE_GROUPS = (
    (
        "bf16-exact",
        (
            (0.5, 0),
            (2.5, 2),
            (126.5, 126),
            (127.5, 128),
            (-1.5, 0),
            (300.0, 255),
            (float("inf"), 255),
            (float("-inf"), 0),
            (-0.0, 0),
        ),
    ),
)
_FP16B_INT16_EDGE_GROUPS = (
    (
        "bf16-exact",
        (
            (0.5, 0),
            (2.5, 2),
            (126.5, 126),
            (127.5, 128),
            (-1.5, -2),
            (300.0, 300),
            (float("inf"), 32767),
            (float("-inf"), -32767),
            (-0.0, 0),
        ),
    ),
)
_FP16B_UINT16_EDGE_GROUPS = (
    (
        "bf16-exact",
        (
            (0.5, 0),
            (2.5, 2),
            (126.5, 126),
            (127.5, 128),
            (-1.5, 0),
            (300.0, 300),
            (float("inf"), 65535),
            (float("-inf"), 0),
            (-0.0, 0),
        ),
    ),
)


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp16b_to_int8_edge_cases_quasar(dest_sync):
    """Float16_b -> Int8 rounds bf16-exact values and saturates to [-127, 127]."""
    _run_fp32_to_int_edge_case(
        dest_sync[0],
        DataFormat.Int8,
        _FP16B_INT8_EDGE_GROUPS,
        "Float16_b -> Int8",
        DataFormat.Float16_b,
    )


@pytest.mark.quasar
@parametrize(
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
def test_typecast_fp16b_to_uint8_edge_cases_quasar(dest_sync, dest_acc):
    """Float16_b -> UInt8 clamps negatives to 0 and saturates at 255.

    Runs in a 16-bit Dest and in the 32-bit Dest tt-metal uses (SrcA widening, Int32 pack source).
    """
    _run_fp32_to_int_edge_case(
        dest_sync,
        DataFormat.UInt8,
        _FP16B_UINT8_EDGE_GROUPS,
        f"Float16_b -> UInt8, dest_acc={dest_acc.name}",
        DataFormat.Float16_b,
        dest_acc=dest_acc,
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp16b_to_int16_edge_cases_quasar(dest_sync):
    """Float16_b -> Int16 rounds bf16-exact values and saturates to [-32767, 32767]."""
    _run_fp32_to_int_edge_case(
        dest_sync[0],
        DataFormat.Int16,
        _FP16B_INT16_EDGE_GROUPS,
        "Float16_b -> Int16",
        DataFormat.Float16_b,
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_fp16b_to_uint16_edge_cases_quasar(dest_sync):
    """Float16_b -> UInt16 clamps negatives to 0 and saturates at 65535."""
    _run_fp32_to_int_edge_case(
        dest_sync[0],
        DataFormat.UInt16,
        _FP16B_UINT16_EDGE_GROUPS,
        "Float16_b -> UInt16",
        DataFormat.Float16_b,
    )


def _uint16_to_fp32_tile() -> tuple:
    """Repeat the uint16 boundary seeds across one tile, with the fp32 oracle."""
    element_count = DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM
    repeats = math.ceil(element_count / len(_UINT16_TO_FP32_SEEDS))
    inputs = list(_UINT16_TO_FP32_SEEDS) * repeats
    inputs = inputs[:element_count]
    return (
        torch.tensor(inputs, dtype=torch.int64),
        torch.tensor(inputs, dtype=torch.float32),
    )


@pytest.mark.quasar
@parametrize(dest_sync=[DestSync.Half, DestSync.Full])
def test_typecast_uint16_to_fp32_quasar(dest_sync):
    """UInt16 -> Float32 over a full tile of the boundary seeds."""
    dest_sync = dest_sync[0]

    formats = InputOutputFormat(DataFormat.UInt16, DataFormat.Float32)
    variants = generate_quasar_sfpu_format_variants(MathOperation.Typecast, [formats])
    assert len(variants) == 1, (
        "expected exactly one UInt16 -> Float32 Quasar variant, got "
        f"{len(variants)}: {variants}"
    )
    variant = variants[0]

    src_A, expected_flat = _uint16_to_fp32_tile()
    src_B = torch.zeros_like(src_A)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.Typecast),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest
                    if variant.unpack_to_dest
                    else UnpackerEngine.UnpA
                ),
                DEST_SYNC(dest_sync),
                TYPECAST_FORMATS(
                    input_format=variant.sfpu_src,
                    output_format=variant.sfpu_dst,
                ),
            ],
            "runtimes": [
                TILE_COUNT(1),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=1,
                tile_count_B=1,
                tile_count_res=1,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": variant.unpack_to_dest,
            "dest_acc": variant.dest_acc,
        },
    )

    variant.apply_formats(configuration.formats_config)

    res_from_L1 = configuration.run().result
    result = torch.tensor(res_from_L1, dtype=torch.float32)
    assert (
        result.numel() == expected_flat.numel()
    ), f"result has {result.numel()} elements, expected {expected_flat.numel()}"

    period = len(_UINT16_TO_FP32_SEEDS)
    for case_index, value in enumerate(_UINT16_TO_FP32_SEEDS):
        got = result[case_index::period]
        mismatched = (got != float(value)).nonzero().flatten()
        assert mismatched.numel() == 0, (
            f"UInt16 {value} should convert to {float(value)}, got "
            f"{got[mismatched[:8]].tolist()} at {mismatched.numel()} of "
            f"{got.numel()} tile positions"
        )


# Dropout seeding: the mask has no element-wise golden, so check 0-or-x*scale, the dropped fraction,
# varying row-pair masks, and same-seed repeatability. The deterministic endpoints (p = 0 with a
# real scale, p = 1) are fuser YAMLs: sfpu_dropout_real_scale / sfpu_dropout_drop_all.
DROPOUT_DETECTOR_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32], same=True
)

# Nonzero inputs, so a zero output can only mean a drop.
DROPOUT_STIMULI_SPEC = StimuliSpec.uniform(low=0.5, high=10.0)

DROPOUT_HALF_PROBABILITY = DROPOUT_PROBABILITY_MAX // 2
DROPOUT_HALF_FRACTION_BAND = (0.4, 0.6)

DROPOUT_ROW_PAIR_DATUMS = 32
# A mask repeating per row pair gives one distinct mask; independent lanes give ~all distinct.
DROPOUT_MIN_DISTINCT_MASK_FRACTION = 0.9

DROPOUT_SEED_ALT = 0x1234ABCD


def _dropout_config(variant, src_A, src_B, tile_cnt, dropout_params):
    formats = variant.formats
    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.Dropout),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest
                    if variant.unpack_to_dest
                    else UnpackerEngine.UnpA
                ),
                DEST_SYNC(DestSync.Half),
                TYPECAST_FORMATS(),
                dropout_params,
            ],
            "runtimes": [
                TILE_COUNT(tile_cnt),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt,
                tile_count_B=tile_cnt,
                tile_count_res=tile_cnt,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": variant.unpack_to_dest,
            "dest_acc": variant.dest_acc,
        },
    )
    variant.apply_formats(configuration.formats_config)
    return configuration


def _dropout_result(configuration, variant, src_A):
    formats = variant.formats
    res_from_L1 = configuration.run().result
    result = result_tensor(res_from_L1, formats.output_format).to(torch.float32)
    assert (
        result.numel() == src_A.numel()
    ), f"result has {result.numel()} elements, expected {src_A.numel()}"
    return result


def _check_dropout_values(name, src_A, result, scale, output_format):
    """Every output is 0 or x * scale; returns the drop mask."""
    kept = (
        (src_A.to(torch.float32).flatten() * torch.tensor(scale, dtype=torch.float32))
        .to(format_dict[output_format])
        .to(torch.float32)
    )
    dropped = result == 0.0
    stray = ~dropped & (result != kept)
    assert not stray.any(), (
        f"{name}: {int(stray.sum())} of {result.numel()} outputs are neither 0 nor "
        f"x * {scale}; first got {result[stray][:8].tolist()}, "
        f"expected {kept[stray][:8].tolist()}"
    )
    return dropped


def _check_row_pair_masks_vary(name, dropped):
    masks = dropped.reshape(-1, DROPOUT_ROW_PAIR_DATUMS)
    distinct = torch.unique(masks, dim=0).shape[0]
    assert distinct >= DROPOUT_MIN_DISTINCT_MASK_FRACTION * masks.shape[0], (
        f"{name}: only {distinct} distinct masks among {masks.shape[0]} row pairs; "
        "the hash index is not stepping per lane / per row pair"
    )


@pytest.mark.quasar
@parametrize(
    dropout_variant=[
        (MathOperation.Dropout, variant)
        for variant in generate_quasar_sfpu_format_variants(
            MathOperation.Dropout, DROPOUT_DETECTOR_FORMATS
        )
    ],
)
def test_dropout_reseed_quasar(dropout_variant):
    """Seeds A, A, B at p = 1/2: masks look random, the same seed repeats the mask, a different one changes it."""
    _, variant = dropout_variant[0]
    formats = variant.formats

    src_A, tile_cnt, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=TENSOR_DIMS[0],
        stimuli_format_B=formats.input_format,
        input_dimensions_B=TENSOR_DIMS[0],
        spec_A=DROPOUT_STIMULI_SPEC,
        spec_B=DROPOUT_STIMULI_SPEC,
    )
    seeds = (DROPOUT_SEED, DROPOUT_SEED, DROPOUT_SEED_ALT)
    configurations = [
        _dropout_config(
            variant,
            src_A,
            src_B,
            tile_cnt,
            SFPU_DROPOUT_PARAMS(
                dropout_probability=DROPOUT_HALF_PROBABILITY, dropout_seed=seed
            ),
        )
        for seed in seeds
    ]
    # Build every ELF first: in the split flow, run() ends the compile step after one config.
    for configuration in configurations:
        configuration.prepare()

    masks = [
        _check_dropout_values(
            f"seed {seed:#x}",
            src_A,
            _dropout_result(configuration, variant, src_A),
            DROPOUT_SCALE,
            formats.output_format,
        )
        for seed, configuration in zip(seeds, configurations)
    ]

    min_frac, max_frac = DROPOUT_HALF_FRACTION_BAND
    for seed, mask in zip(seeds, masks):
        dropped_frac = mask.float().mean().item()
        assert min_frac <= dropped_frac <= max_frac, (
            f"seed {seed:#x}: dropped fraction {dropped_frac:.4f} outside "
            f"[{min_frac}, {max_frac}] at p = 1/2"
        )
        _check_row_pair_masks_vary(f"seed {seed:#x}", mask)

    same_seed_diff = int((masks[0] != masks[1]).sum())
    assert same_seed_diff == 0, (
        f"seed {DROPOUT_SEED:#x} run twice gave masks differing in {same_seed_diff} of "
        f"{masks[0].numel()} datums; dropout_init does not reseed deterministically"
    )
    alt_seed_diff = int((masks[0] != masks[2]).sum())
    assert alt_seed_diff > 0, (
        f"seeds {DROPOUT_SEED:#x} and {DROPOUT_SEED_ALT:#x} gave identical masks; "
        "dropout_init does not reach the hash key"
    )


# The tests above run the named kernels (calculate_*), exp and square excepted. These are the same tests built with
# SFPU_OP_TYPES, which runs every op through its op type and never through a named kernel: a case whose op has no
# op type on its Dest family does not build or stops at an LLK_ASSERT, so a twin leaves such cases out (keep=).
# The tests with no twin run ops that have no op type, or are the SFPU_COMPUTE_API_KERNELS test.
test_eltwise_unary_sfpu_dest_depth_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_dest_depth_quasar
)
test_eltwise_unary_sfpu_op_types_quasar = op_types_twin(test_eltwise_unary_sfpu_quasar)
test_eltwise_unary_sfpu_tail_iterations_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_tail_iterations_quasar
)
# The comparisons with zero have an op type on a float and on an Int32 Dest, signbit on a float Dest.
test_eltwise_unary_sfpu_comp_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_comp_quasar,
    keep=lambda mathop, formats, **_: mathop in COMP_OPS
    and formats.input_format == DataFormat.Int32,
)
test_eltwise_unary_sfpu_int32_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_int32_quasar
)
# Dropout, cumsum, cumprod and ema have no op type.
test_eltwise_unary_sfpu_qsr_extra_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_qsr_extra_quasar,
    keep=lambda mathop, **_: mathop
    not in (
        MathOperation.Dropout,
        MathOperation.Cumsum,
        MathOperation.Cumprod,
        MathOperation.Ema,
    ),
)
test_unary_max_min_scalar_op_types_quasar = op_types_twin(
    test_unary_max_min_scalar_quasar
)
# Relu, relu_min, relu_max and clamp have a float op type only.
test_eltwise_unary_sfpu_int32_twos_complement_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_int32_twos_complement_quasar,
    keep=lambda int32_case, **_: int32_case.mathop in [MathOperation.Neg, *COMP_OPS],
)
test_eltwise_unary_sfpu_heaviside_edges_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_heaviside_edges_quasar
)
test_eltwise_unary_sfpu_float_class_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_float_class_quasar
)
test_eltwise_unary_sfpu_zero_comp_edges_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_zero_comp_edges_quasar
)
test_eltwise_unary_sfpu_inverse_trig_edges_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_inverse_trig_edges_quasar
)
test_eltwise_unary_sfpu_sigmoid_edges_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_sigmoid_edges_quasar
)
# Signbit has an op type on a float Dest.
test_eltwise_unary_sfpu_signbit_fpu_route_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_signbit_fpu_route_quasar,
    keep=lambda format_variant, **_: not format_variant.formats.input_format.is_integer(),
)
test_eltwise_unary_sfpu_overwrite_op_types_quasar = op_types_twin(
    test_eltwise_unary_sfpu_overwrite_quasar
)


# Int32 op types on a sign-magnitude Dest (SM32). Op types only: the named kernels the dispatch calls for these
# ops take a two's-complement Dest. Functional only, with no perf pair.
# The fill value sfpu_operations_quasar.h passes on a sign-magnitude Dest (the negated fill default) and the
# comparand it passes to the Int32 comparisons with a scalar (kUnaryCompInt32Scalar). Negative: positive
# values have one word in both encodings.
_SM32_FILL_VALUE = -5
_INT32_COMP_SCALAR = -1000
# The value whose sign-magnitude word is the two's-complement word of the comparand.
_SM32_COMP_SCALAR_WORD_ALIAS = -(_INT32_COMP_SCALAR & _INT32_MAX)
_INT32_SCALAR_COMP_REFERENCES = (
    ("gt", MathOperation.UnaryGt, lambda x: int(x > _INT32_COMP_SCALAR)),
    ("lt", MathOperation.UnaryLt, lambda x: int(x < _INT32_COMP_SCALAR)),
    ("ge", MathOperation.UnaryGe, lambda x: int(x >= _INT32_COMP_SCALAR)),
    ("le", MathOperation.UnaryLe, lambda x: int(x <= _INT32_COMP_SCALAR)),
    ("eq", MathOperation.UnaryEq, lambda x: int(x == _INT32_COMP_SCALAR)),
    ("ne", MathOperation.UnaryNe, lambda x: int(x != _INT32_COMP_SCALAR)),
)
_SM32_RANDOM_LANES = 128


def _sm32_values(reference, *centres: int) -> tuple:
    """_int32_straddle lanes, then seeded draws over the whole sign-magnitude range (INT32_MIN has no
    encoding there), without the lanes whose result would be INT32_MIN.
    """
    draws = np.random.default_rng(0).integers(
        -_INT32_MAX, _INT32_MAX, size=_SM32_RANDOM_LANES, endpoint=True
    )
    values = _int32_straddle(*centres) + tuple(int(v) for v in draws)
    return tuple(v for v in values if reference(v) != _INT32_MIN)


def _sm32_case(
    name, mathop, reference, *centres, zero_comp_casts=False, plant_int_min=False
) -> Int32TwosComplementCase:
    return Int32TwosComplementCase(
        name,
        mathop,
        _sm32_values(reference, *centres),
        reference,
        (SFPU_UNARY_SIGN_MAGNITUDE(True, zero_comp_casts),),
        plant_int_min=plant_int_min,
        sign_magnitude=True,
    )


def _int32_sign_magnitude_cases() -> List[Int32TwosComplementCase]:
    scalar = UNARY_BITWISE_SCALAR
    comparand = _INT32_COMP_SCALAR
    cases = [
        _sm32_case("abs", MathOperation.AbsInt32, abs, 0, 123456789, -123456789),
        _sm32_case("fill", MathOperation.Fill, lambda x: _SM32_FILL_VALUE, 0),
        _sm32_case(
            "not", MathOperation.BitwiseNot, lambda x: ~x, 0, 123456789, -123456789
        ),
    ]
    for name, mathop, reference in (
        ("and", MathOperation.UnaryBitwiseAnd, lambda x: x & scalar),
        ("or", MathOperation.UnaryBitwiseOr, lambda x: x | scalar),
        ("xor", MathOperation.UnaryBitwiseXor, lambda x: x ^ scalar),
    ):
        cases.append(_sm32_case(name, mathop, reference, 0, scalar, -scalar))
    for name, mathop, reference in _INT32_SCALAR_COMP_REFERENCES:
        cases.append(
            _sm32_case(
                name,
                mathop,
                reference,
                comparand,
                -comparand,
                0,
                _SM32_COMP_SCALAR_WORD_ALIAS,
            )
        )
    for name, mathop, reference in _INT32_ZERO_COMP_REFERENCES:
        # The planted word is -0, which both op types take as zero: op::ZeroComp reads the sign-magnitude
        # word, and the cast op::CompIntZero starts with turns -0 into 0. Read as two's complement the word
        # is INT32_MIN, so eqz, nez, ltz and gez tell the two layouts apart on it; gtz and lez cannot.
        def reference_with_negative_zero(x, reference=reference):
            return reference(0 if x == _INT32_MIN else x)

        for suffix, zero_comp_casts in (("", False), ("_cast", True)):
            cases.append(
                _sm32_case(
                    f"{name}{suffix}",
                    mathop,
                    reference_with_negative_zero,
                    0,
                    zero_comp_casts=zero_comp_casts,
                    plant_int_min=True,
                )
            )
    return cases


@pytest.mark.quasar
@parametrize(
    int32_case=_int32_sign_magnitude_cases(),
    input_dimensions=runtime([[64, 64]]),
)
def test_eltwise_unary_sfpu_int32_sign_magnitude_op_types_quasar(
    int32_case, input_dimensions
):
    """Int32 abs, fill, bitwise and comparison op types on a sign-magnitude Int32 Dest."""
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    with op_types():
        run_eltwise_unary_sfpu_quasar(
            formats,
            DestAccumulation.Yes,
            int32_case.mathop,
            ApproximationMode.No,
            input_dimensions,
            DestSync.Half,
            int32_case=int32_case,
        )


# The Int32 comparisons with a scalar on a two's-complement Dest (op::CompUnaryInt on I32). Op types only: the
# dispatch calls no named kernel for them on an Int32 Dest. Functional only, with no perf pair.
def _int32_scalar_comp_cases() -> List[Int32TwosComplementCase]:
    return [
        Int32TwosComplementCase(
            name,
            mathop,
            _int32_straddle(_INT32_COMP_SCALAR, -_INT32_COMP_SCALAR, 0),
            reference,
            plant_int_min=True,
        )
        for name, mathop, reference in _INT32_SCALAR_COMP_REFERENCES
    ]


@pytest.mark.quasar
@parametrize(
    int32_case=_int32_scalar_comp_cases(),
    input_dimensions=runtime([[64, 64]]),
)
def test_eltwise_unary_sfpu_int32_scalar_comp_op_types_quasar(
    int32_case, input_dimensions
):
    """Int32 comparison-with-a-scalar op types on a two's-complement Int32 Dest."""
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    with op_types():
        run_eltwise_unary_sfpu_quasar(
            formats,
            DestAccumulation.Yes,
            int32_case.mathop,
            ApproximationMode.No,
            input_dimensions,
            DestSync.Half,
            int32_case=int32_case,
        )
