# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Isolated binary SFPU ops on SrcS: UNPACK2 (UNP_S) x2 -> SrcS -> SFPU -> PACK1 -> L1.
No MATH kernel. One kernel source serves every op mapped in sfpu_srcs_operations_quasar.h; the op is a template
parameter.
"""

import math

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import BinarySFPUGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathOperation, format_dict
from helpers.param_config import (
    flat_axes,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import MATH_OP, TILE_COUNT
from helpers.utils import passed_test, result_tensor

# Two operands each capped at 45% of the format maximum: |a| + |b| <= 90% of it.
SUM_RANGE_SAFETY_FACTOR = 0.45
# Applied to sqrt(format maximum): |a * b| <= 81% of it.
PRODUCT_RANGE_SAFETY_FACTOR = 0.9
# atan2 operands, as in the Dest binary sweep: mixed signs reach all four quadrants.
ATAN2_INPUT_RANGE = 5.0

SRCS_COMPARE_OPS = [
    MathOperation.SfpuElwLt,
    MathOperation.SfpuElwGt,
    MathOperation.SfpuElwLe,
    MathOperation.SfpuElwGe,
]

# Float ADD is covered by test_isolate_sfpu_add_quasar.
SRCS_BINARY_OPS = [
    MathOperation.SfpuElwsub,
    MathOperation.SfpuElwrsub,
    MathOperation.SfpuElwmul,
    MathOperation.SfpuAtan2,
    MathOperation.SfpuBinaryMax,
    MathOperation.SfpuBinaryMin,
] + SRCS_COMPARE_OPS

# The UNP_S MX decode port does not depend on the op; the square and add SrcS tests cover it.
SRCS_BINARY_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

SRCS_BINARY_FLAT_NAMES = ("mathop", "formats", "dest_acc", "input_dimensions")

# Four tiles: the single-tile case is covered by the add SrcS test.
SRCS_BINARY_COMBINATIONS = [
    (mathop, fmt, dest_acc, runtime([64, 64]))
    for mathop in SRCS_BINARY_OPS
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        SRCS_BINARY_FORMATS
    )
    # A 16-bit SrcS does not depend on dest_acc: one run per format pair.
    if fmt.input_format.is_32_bit() or dest_acc == DestAccumulation.No
]


def _magnitude_cap(mathop, data_format):
    """Largest operand magnitude that keeps the op's result inside data_format."""
    elem_max = format_elem_max(data_format)
    if mathop == MathOperation.SfpuElwmul:
        return math.sqrt(elem_max) * PRODUCT_RANGE_SAFETY_FACTOR
    if mathop == MathOperation.SfpuAtan2:
        return ATAN2_INPUT_RANGE
    return elem_max * SUM_RANGE_SAFETY_FACTOR


def _srcs_binary_golden(mathop, formats, input_dimensions, src_A, src_B, tile_cnt_A):
    # SrcS path is untilized, so skip_tilize=True; A and B are concatenated and indexed by tile offset.
    generate_golden = get_golden_generator(BinarySFPUGolden)
    return generate_golden(
        mathop,
        torch.cat([src_A, src_B]),
        0,  # src1_idx: first tile of A
        tile_cnt_A,  # src2_idx: first tile of B
        0,  # dst_idx: write result starting at tile 0
        tile_cnt_A * 32,  # num_iterations: 32 rows per tile
        [input_dimensions[0] * 2, input_dimensions[1]],
        formats.output_format,
        skip_tilize=True,
        input_format=formats.input_format,
    )[: src_A.numel()]


def _run_srcs_binary(
    mathop,
    formats,
    dest_acc,
    src_A,
    src_B,
    tile_cnt_A,
    golden_tensor,
    source="sources/quasar/isolate_sfpu_srcs_binary_quasar_test.cpp",
):
    configuration = TestConfig(
        source,
        formats,
        templates=[MATH_OP(mathop=mathop)],
        runtimes=[TILE_COUNT(tile_cnt_A)],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=4,
            # Int32 tiles in L1 are two's complement, as a DFB holds them; unpacker 2 and packer 1 move the words.
            twos_complement=True,
        ),
        unpack_to_srcs=True,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


@pytest.mark.quasar
@parametrize(**flat_axes(SRCS_BINARY_FLAT_NAMES, SRCS_BINARY_COMBINATIONS))
def test_isolate_sfpu_srcs_binary_quasar(mathop, formats, dest_acc, input_dimensions):
    """out = op(in0, in1) on the SrcS path, for the ops in SRCS_BINARY_OPS."""

    torch.manual_seed(42)

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    min_magnitude, max_magnitude = compute_safe_input_magnitude_range(
        formats.input_format,
        formats.output_format,
        input_magnitude_cap=_magnitude_cap(mathop, formats.input_format),
        output_magnitude_cap=_magnitude_cap(mathop, formats.output_format),
    )
    src_A = apply_log_uniform_magnitudes(
        src_A,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=3,
    )
    src_B = apply_log_uniform_magnitudes(
        src_B,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=5,
    )
    if mathop in SRCS_COMPARE_OPS:
        # Random operands are never equal; every fourth pair is, so le / ge see equality.
        src_B[::4] = src_A[::4]

    golden_tensor = _srcs_binary_golden(
        mathop, formats, input_dimensions, src_A, src_B, tile_cnt_A
    )
    _run_srcs_binary(mathop, formats, dest_acc, src_A, src_B, tile_cnt_A, golden_tensor)


# One tile each: ops whose operands come from a domain of their own.
SRCS_TILE_DIMENSIONS = [32, 32]
SRCS_TILE_ELEMENTS = SRCS_TILE_DIMENSIONS[0] * SRCS_TILE_DIMENSIONS[1]


def _uniform(low, high):
    return torch.empty(SRCS_TILE_ELEMENTS).uniform_(low, high)


def _away_from_zero(low, high):
    """Both signs, magnitude in [low, high)."""
    sign = torch.randint(0, 2, (SRCS_TILE_ELEMENTS,)) * 2 - 1
    return sign * _uniform(low, high)


def _isclose_other(a):
    # Every other lane is equal, the rest are far apart.
    b = a.clone()
    b[1::2] = a[1::2] * 1.5 + 1.0
    return b


# op -> (in0, in1 from in0) as float32; both are then cast to the input format.
SRCS_BINARY_DOMAIN_STIMULI = {
    # Denominators away from zero, as in the Dest sweep.
    MathOperation.SfpuElwdiv: (
        lambda: _away_from_zero(0.25, 4.0),
        lambda a: _away_from_zero(0.25, 4.0),
    ),
    MathOperation.SfpuBinaryFmod: (
        lambda: _uniform(-100.0, 100.0),
        lambda a: _away_from_zero(0.5, 8.0),
    ),
    MathOperation.SfpuBinaryRemainder: (
        lambda: _uniform(-100.0, 100.0),
        lambda a: _away_from_zero(0.5, 8.0),
    ),
    MathOperation.SfpuElwpow: (
        lambda: _uniform(0.5, 4.0),
        lambda a: _uniform(-3.0, 3.0),
    ),
    MathOperation.SfpuLogaddexp: (
        lambda: _uniform(-10.0, 10.0),
        lambda a: _uniform(-10.0, 10.0),
    ),
    MathOperation.SfpuLogaddexp2: (
        lambda: _uniform(-10.0, 10.0),
        lambda a: _uniform(-10.0, 10.0),
    ),
    MathOperation.SfpuIsclose: (lambda: _uniform(-100.0, 100.0), _isclose_other),
    # in1 = exp(-in0), the operand the kernel takes next to x.
    MathOperation.SfpuLogsigmoid: (
        lambda: _uniform(-8.0, 8.0),
        lambda a: torch.exp(-a),
    ),
    # in1 = log(in0); in0 >= 0.5 needs no reflection.
    MathOperation.SfpuLgammaStirlingFp32: (lambda: _uniform(0.5, 20.0), torch.log),
    MathOperation.SfpuClampedSiluGlu: (
        lambda: _uniform(-12.0, 12.0),
        lambda a: _uniform(-12.0, 12.0),
    ),
    MathOperation.SfpuSituGlu: (
        lambda: _uniform(-12.0, 12.0),
        lambda a: _uniform(-12.0, 12.0),
    ),
    # in1 is the mask: half of its lanes are zero.
    MathOperation.SfpuMask: (
        lambda: _uniform(-250.0, 250.0),
        lambda a: torch.randint(0, 2, (SRCS_TILE_ELEMENTS,)).to(torch.float32),
    ),
    MathOperation.SfpuMaskPosinf: (
        lambda: _uniform(-250.0, 250.0),
        lambda a: torch.randint(0, 2, (SRCS_TILE_ELEMENTS,)).to(torch.float32),
    ),
}

SRCS_BINARY_DOMAIN_COMBINATIONS = [
    (mathop, fmt, dest_acc)
    for mathop in SRCS_BINARY_DOMAIN_STIMULI
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        SRCS_BINARY_FORMATS
    )
    # A 16-bit SrcS does not depend on dest_acc: one run per format pair.
    if fmt.input_format.is_32_bit() or dest_acc == DestAccumulation.No
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(("mathop", "formats", "dest_acc"), SRCS_BINARY_DOMAIN_COMBINATIONS)
)
def test_isolate_sfpu_srcs_binary_domain_quasar(mathop, formats, dest_acc):
    """out = op(in0, in1) on the SrcS path, one tile, for the ops in SRCS_BINARY_DOMAIN_STIMULI."""

    torch.manual_seed(42)

    torch_format = format_dict[formats.input_format]
    make_a, make_b = SRCS_BINARY_DOMAIN_STIMULI[mathop]
    src_A = make_a().to(torch_format)
    src_B = make_b(src_A.to(torch.float32)).to(torch_format)

    golden_tensor = _srcs_binary_golden(
        mathop, formats, SRCS_TILE_DIMENSIONS, src_A, src_B, 1
    )
    _run_srcs_binary(mathop, formats, dest_acc, src_A, src_B, 1, golden_tensor)


# Int32 SrcS slices. Unpacker 2 and packer 1 move the Int32 words of L1 as they are: two's complement here
# (twos_complement=True), as a DFB holds them, so the references are plain integer math. Ranges keep every input
# and result away from INT_MIN.
_INT30 = 2**30


def _ints(low, high):
    """Int32 in [low, high]."""
    return torch.randint(low, high + 1, (SRCS_TILE_ELEMENTS,), dtype=torch.int64)


def _nonzero_ints(high):
    """Both signs, magnitude in [1, high]."""
    return (torch.randint(0, 2, (SRCS_TILE_ELEMENTS,)) * 2 - 1) * _ints(1, high)


def _wrap_int32(value):
    return (value + 2**31) % 2**32 - 2**31


def _trunc_div(a, b):
    quotient = abs(a) // abs(b)
    return -quotient if (a < 0) != (b < 0) else quotient


def _mul_sm_shift23(a, b):
    magnitude = (abs(a) * abs(b)) >> 23
    return -magnitude if (a < 0) != (b < 0) else magnitude


# id -> (op, in0, in1, exact reference)
SRCS_BINARY_INT32_CASES = {
    "mul": (
        MathOperation.SfpuMulInt32,
        lambda: _ints(-1000, 1000),
        lambda: _ints(-1000, 1000),
        lambda a, b: a * b,
    ),
    # in1 is a Q0.23 scale; the result is exact below 2**23.
    "mul_sm_shift23": (
        MathOperation.SfpuMulSmShift23,
        lambda: _ints(-(2**22), 2**22),
        lambda: _ints(-(2**23), 2**23),
        _mul_sm_shift23,
    ),
    # Dividends inside the range the Blackhole sweep runs these with.
    "div_trunc": (
        MathOperation.SfpuDivInt32,
        lambda: _ints(-8_000_000, 8_000_000),
        lambda: _nonzero_ints(1000),
        _trunc_div,
    ),
    "div_floor": (
        MathOperation.SfpuDivInt32Floor,
        lambda: _ints(-8_000_000, 8_000_000),
        lambda: _nonzero_ints(1000),
        lambda a, b: a // b,
    ),
    "rsub": (
        MathOperation.SfpuRsubInt32,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(-_INT30, _INT30),
        lambda a, b: b - a,
    ),
    "gcd": (
        MathOperation.SfpuGcd,
        lambda: _ints(1, 100_000),
        lambda: _ints(1, 100_000),
        math.gcd,
    ),
    "lcm": (
        MathOperation.SfpuLcm,
        lambda: _ints(1, 20_000),
        lambda: _ints(1, 20_000),
        math.lcm,
    ),
    "bitwise_and": (
        MathOperation.SfpuBitwiseAnd,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(-_INT30, _INT30),
        lambda a, b: a & b,
    ),
    "bitwise_or": (
        MathOperation.SfpuBitwiseOr,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(-_INT30, _INT30),
        lambda a, b: a | b,
    ),
    "bitwise_xor": (
        MathOperation.SfpuBitwiseXor,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(-_INT30, _INT30),
        lambda a, b: a ^ b,
    ),
    # No bit leaves the word.
    "left_shift": (
        MathOperation.SfpuElwLeftShift,
        lambda: _ints(-(2**14), 2**14),
        lambda: _ints(0, 15),
        lambda a, b: a << b,
    ),
    "right_shift": (
        MathOperation.SfpuElwRightShift,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(0, 30),
        lambda a, b: a >> b,
    ),
    "logical_right_shift": (
        MathOperation.SfpuElwLogicalRightShift,
        lambda: _ints(-_INT30, _INT30),
        lambda: _ints(0, 30),
        lambda a, b: _wrap_int32((a & 0xFFFFFFFF) >> b),
    ),
    # A narrow range, so equal operands are common.
    "lt": (
        MathOperation.SfpuElwLt,
        lambda: _ints(-4, 4),
        lambda: _ints(-4, 4),
        lambda a, b: int(a < b),
    ),
    "gt": (
        MathOperation.SfpuElwGt,
        lambda: _ints(-4, 4),
        lambda: _ints(-4, 4),
        lambda a, b: int(a > b),
    ),
    "le": (
        MathOperation.SfpuElwLe,
        lambda: _ints(-4, 4),
        lambda: _ints(-4, 4),
        lambda a, b: int(a <= b),
    ),
    "ge": (
        MathOperation.SfpuElwGe,
        lambda: _ints(-4, 4),
        lambda: _ints(-4, 4),
        lambda a, b: int(a >= b),
    ),
}

SRCS_BINARY_INT32_FORMATS = input_output_formats([DataFormat.Int32], same=True)


@pytest.mark.quasar
@parametrize(
    case=list(SRCS_BINARY_INT32_CASES),
    **flat_axes(
        ("formats", "dest_acc"),
        generate_quasar_srcs_format_dest_acc_combinations(SRCS_BINARY_INT32_FORMATS),
    ),
)
def test_isolate_sfpu_srcs_binary_int32_quasar(case, formats, dest_acc):
    """Int32 out = op(in0, in1) on the SrcS path, one tile, against an exact integer reference."""

    torch.manual_seed(42)

    mathop, make_a, make_b, reference = SRCS_BINARY_INT32_CASES[case]
    a, b = make_a(), make_b()
    golden_tensor = torch.tensor(
        [reference(int(x), int(y)) for x, y in zip(a, b)], dtype=torch.int32
    )
    _run_srcs_binary(
        mathop,
        formats,
        dest_acc,
        a.to(torch.int32),
        b.to(torch.int32),
        1,
        golden_tensor,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        ("formats", "dest_acc"),
        generate_quasar_srcs_format_dest_acc_combinations(
            [InputOutputFormat(DataFormat.Int32, DataFormat.Float32)]
        ),
    )
)
def test_isolate_sfpu_srcs_div_int32_quasar(formats, dest_acc):
    """Float32 out = in0 / in1 of two Int32 SrcS slices (op::DivInt32), one tile."""

    torch.manual_seed(42)

    a, b = _ints(-1_000_000, 1_000_000), _nonzero_ints(1000)
    golden_tensor = a.to(torch.float32) / b.to(torch.float32)
    _run_srcs_binary(
        MathOperation.SfpuElwdiv,
        formats,
        dest_acc,
        a.to(torch.int32),
        b.to(torch.int32),
        1,
        golden_tensor,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        ("formats", "dest_acc"),
        generate_quasar_srcs_format_dest_acc_combinations(
            [InputOutputFormat(DataFormat.Float32, DataFormat.Int32)]
        ),
    )
)
def test_isolate_sfpu_srcs_quant_quasar(formats, dest_acc):
    """Int32 out = round(in0 * scale) saturated to [-128, 127], of two Float32 SrcS slices (op::Quant, zero point
    0), one tile."""

    torch.manual_seed(42)

    # Integer operands and integer scales: the product is an integer, so there is no rounding to decide.
    a, scale = _ints(-1000, 1000), _ints(1, 4)
    # The kernel saturates the result to the int8 range; the inputs reach both ends and the inside of it.
    golden_tensor = (a * scale).clamp(-128, 127).to(torch.int32)
    _run_srcs_binary(
        MathOperation.SfpuQuant,
        formats,
        dest_acc,
        a.to(torch.float32),
        scale.to(torch.float32),
        1,
        golden_tensor,
    )


SRCS_COMPARE_INT_FLAT_NAMES = ("mathop", "formats", "dest_acc")

SRCS_COMPARE_INT_COMBINATIONS = [
    (mathop, fmt, dest_acc)
    for mathop in SRCS_COMPARE_OPS
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        input_output_formats([DataFormat.Int32], same=True)
    )
]

INT32_MAX = torch.iinfo(torch.int32).max

# (in0, in1) at the ends of the Int32 range: opposite signs whose difference leaves the Int32 range, in both operand
# orders, neighbours of the same sign, and equal operands.
SRCS_COMPARE_INT_EDGE_PAIRS = [
    (INT32_MAX, -1),
    (-1, INT32_MAX),
    (1, -INT32_MAX),
    (-INT32_MAX, 1),
    (2, -INT32_MAX),
    (-INT32_MAX, 2),
    (INT32_MAX, -INT32_MAX),
    (-INT32_MAX, INT32_MAX),
    (INT32_MAX - 1, INT32_MAX),
    (INT32_MAX, INT32_MAX - 1),
    (-INT32_MAX, 1 - INT32_MAX),
    (1 - INT32_MAX, -INT32_MAX),
    (INT32_MAX, INT32_MAX),
    (-INT32_MAX, -INT32_MAX),
    (0, 0),
    (-1, -1),
]


@pytest.mark.quasar
@parametrize(**flat_axes(SRCS_COMPARE_INT_FLAT_NAMES, SRCS_COMPARE_INT_COMBINATIONS))
def test_isolate_sfpu_srcs_compare_int_quasar(mathop, formats, dest_acc):
    """Int32 out = (in0 OP in1) on the SrcS path, for the ordering compares, over the whole Int32 range.

    A regression test with no perf pair: operands of opposite signs whose difference leaves the Int32 range.
    """

    torch.manual_seed(42)

    input_dimensions = [32, 32]
    # INT32_MIN is left out, as in the Int32 SrcS tests above.
    spec = StimuliSpec.uniform(low=float(-INT32_MAX), high=float(INT32_MAX - 1))
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    edge_pairs = torch.tensor(SRCS_COMPARE_INT_EDGE_PAIRS, dtype=src_A.dtype)
    src_A[: len(edge_pairs)] = edge_pairs[:, 0]
    src_B[: len(edge_pairs)] = edge_pairs[:, 1]

    golden_tensor = _srcs_binary_golden(
        mathop, formats, input_dimensions, src_A, src_B, tile_cnt_A
    )
    _run_srcs_binary(
        mathop,
        formats,
        dest_acc,
        src_A,
        src_B,
        tile_cnt_A,
        golden_tensor,
        source="sources/quasar/isolate_sfpu_srcs_compare_int_quasar_test.cpp",
    )
