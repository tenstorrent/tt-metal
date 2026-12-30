# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Isolated unary SFPU ops on SrcS: UNPACK2 (UNP_S) -> SrcS -> SFPU -> PACK1 -> L1.
No MATH kernel. One kernel source serves every op mapped in sfpu_srcs_operations_quasar.h; the op is a template
parameter.
"""

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import UnarySFPUGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathOperation, format_dict
from helpers.param_config import (
    flat_axes,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.sfpu_accuracy_budget import assert_against_contract
from helpers.sfpu_dispatch_constants import (
    RSUB_INT32_SCALAR,
    UNARY_BITWISE_SCALAR,
    UNARY_COMP_THRESHOLD,
    UNARY_MAX_MIN_VALUE,
)
from helpers.sfpu_domains import for_op
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import MATH_OP, TILE_COUNT
from helpers.utils import passed_test, result_tensor

# Two groups, algebraic and transcendental, one test function each.
SRCS_UNARY_ALGEBRAIC_OPS = [
    MathOperation.Abs,
    MathOperation.Add1,
    MathOperation.CastFp32ToFp16a,
    MathOperation.Ceil,
    MathOperation.Floor,
    MathOperation.Frac,
    MathOperation.Hardmish,
    MathOperation.Hardsigmoid,
    MathOperation.Identity,
    MathOperation.Mish,
    MathOperation.Neg,
    MathOperation.Reciprocal,
    MathOperation.Relu,
    MathOperation.Rsqrt,
    MathOperation.Sign,
    MathOperation.Softsign,
    MathOperation.Sqrt,
    MathOperation.Trunc,
]

SRCS_UNARY_TRANSCENDENTAL_OPS = [
    MathOperation.Acos,
    MathOperation.Acosh,
    MathOperation.Asin,
    MathOperation.Asinh,
    MathOperation.Atan,
    MathOperation.Atanh,
    MathOperation.Cbrt,
    MathOperation.Cos,
    MathOperation.Cosh,
    MathOperation.Digamma,
    MathOperation.Erf,
    MathOperation.Erfc,
    MathOperation.Exp2,
    MathOperation.Expm1,
    MathOperation.Gelu,
    MathOperation.I1,
    MathOperation.Lgamma,
    MathOperation.Log,
    MathOperation.Log1p,
    MathOperation.Sigmoid,
    MathOperation.Silu,
    MathOperation.Sin,
    MathOperation.Sinh,
    MathOperation.Tanh,
    MathOperation.TanhDerivative,
    MathOperation.Tanhshrink,
]

# Ops with run-time values: the kernel passes the values of the Dest dispatch (unary_op_values in
# sfpu_operations_quasar.h), which UnarySFPUGolden models through sfpu_dispatch_constants.py.
SRCS_UNARY_VALUE_OPS = [
    MathOperation.Celu,
    MathOperation.Clamp,
    MathOperation.Elu,
    MathOperation.Fmod,
    MathOperation.Hardshrink,
    MathOperation.Hardtanh,
    MathOperation.Heaviside,
    MathOperation.Log10,
    MathOperation.LogWithBase,
    MathOperation.Lrelu,
    MathOperation.Polygamma,
    MathOperation.Prelu,
    MathOperation.Rdiv,
    MathOperation.ReluMax,
    MathOperation.ReluMin,
    MathOperation.Remainder,
    MathOperation.Round,
    MathOperation.Rpow,
    MathOperation.Selu,
    MathOperation.Softcap,
    MathOperation.Softplus,
    MathOperation.Softshrink,
    MathOperation.Threshold,
    MathOperation.UnaryEq,
    MathOperation.UnaryGe,
    MathOperation.UnaryGt,
    MathOperation.UnaryLe,
    MathOperation.UnaryLt,
    MathOperation.UnaryMax,
    MathOperation.UnaryMin,
    MathOperation.UnaryNe,
    MathOperation.UnaryPower,
    MathOperation.UnaryPowerIterative,
    MathOperation.Xielu,
]

# Predicates (a 1 / 0 result), and the ops without values the two groups above do not hold.
SRCS_UNARY_SINGLE_TILE_OPS = [
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanZero,
    MathOperation.LessThanEqualZero,
    MathOperation.GreaterThanEqualZero,
    MathOperation.Isfinite,
    MathOperation.Isinf,
    MathOperation.Isnan,
    MathOperation.Isneginf,
    MathOperation.Isposinf,
    MathOperation.LogicalNot,
    MathOperation.Signbit,
    MathOperation.Erfinv,
    MathOperation.I0,
    MathOperation.SigmoidAppx,
    MathOperation.Tan,
]

# Atanh is narrower than the op's domain: the suite tolerance has no verdict on the infinities at |x| = 1.
# Relu, Softcap, UnaryPowerIterative and the float-class predicates have no entry in sfpu_domains; both signs reach
# both branches of Relu, and Softcap (beta 5) saturates inside +/-20. The predicates see finite inputs only.
# Threshold replaces x at or below 5, so its inputs straddle 5.
# UnaryPowerIterative runs the exponent 3 (kSrcsPowerIterativeExponent in sfpu_srcs_operations_quasar.h), the one
# UnarySFPUGolden models.
SRCS_UNARY_INPUT_RANGES = {
    MathOperation.Atanh: (-0.9, 0.9),
    MathOperation.Log10: (1e-4, 1000.0),
    MathOperation.Relu: (-10.0, 10.0),
    MathOperation.Softcap: (-20.0, 20.0),
    MathOperation.Threshold: (0.0, 10.0),
    # x ** 3 stays far from the fp32 limits.
    MathOperation.UnaryPowerIterative: (-1.75, 1.75),
    MathOperation.Isfinite: (-10.0, 10.0),
    MathOperation.Isinf: (-10.0, 10.0),
    MathOperation.Isnan: (-10.0, 10.0),
    MathOperation.Isneginf: (-10.0, 10.0),
    MathOperation.Isposinf: (-10.0, 10.0),
}

# Ops that compare against a value: both signs around it, and the value itself so the tie is reached.
SRCS_UNARY_TIE_VALUES = {
    **{op: 0.0 for op in SRCS_UNARY_SINGLE_TILE_OPS[:6]},
    MathOperation.LogicalNot: 0.0,
    MathOperation.UnaryMax: UNARY_MAX_MIN_VALUE,
    MathOperation.UnaryMin: UNARY_MAX_MIN_VALUE,
    **{
        op: UNARY_COMP_THRESHOLD
        for op in (
            MathOperation.UnaryEq,
            MathOperation.UnaryNe,
            MathOperation.UnaryGe,
            MathOperation.UnaryGt,
            MathOperation.UnaryLe,
            MathOperation.UnaryLt,
        )
    },
}
SRCS_UNARY_TIE_SPAN = 4.0

# The UNP_S MX decode port does not depend on the op; the square and add SrcS tests cover it.
SRCS_UNARY_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

SRCS_UNARY_FLAT_NAMES = ("mathop", "formats", "dest_acc", "input_dimensions")


def _combinations(mathops, input_dimensions=(64, 64)):
    # Four tiles by default: the single-tile case is covered by the square SrcS test.
    return [
        (mathop, fmt, dest_acc, runtime(list(input_dimensions)))
        for mathop in mathops
        for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
            SRCS_UNARY_FORMATS
        )
        # A 16-bit SrcS does not depend on dest_acc: one run per format pair.
        if fmt.input_format.is_32_bit() or dest_acc == DestAccumulation.No
    ]


def _run_srcs_unary(mathop, formats, dest_acc, input_dimensions):
    """y = op(x) on the SrcS path."""

    torch.manual_seed(42)

    # Inputs come from the op's own domain, the one the Dest test draws from.
    if mathop in SRCS_UNARY_TIE_VALUES:
        tie = SRCS_UNARY_TIE_VALUES[mathop]
        spec = StimuliSpec.uniform(
            intervals=[
                (tie - SRCS_UNARY_TIE_SPAN, tie + SRCS_UNARY_TIE_SPAN),
                (tie, tie),
            ]
        )
    elif mathop in SRCS_UNARY_INPUT_RANGES:
        low, high = SRCS_UNARY_INPUT_RANGES[mathop]
        spec = StimuliSpec.uniform(low=low, high=high)
    else:
        spec = for_op(mathop, formats.input_format).spec_A
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    num_faces = 4

    generate_golden = get_golden_generator(UnarySFPUGolden)
    golden_tensor = generate_golden(
        mathop,
        src_A,
        formats.output_format,
        dest_acc,
        formats.input_format,
        input_dimensions,
        unpack_to_srcs=True,
    )

    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_srcs_unary_quasar_test.cpp",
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
            num_faces=num_faces,
        ),
        unpack_to_srcs=True,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    if mathop == MathOperation.SigmoidAppx:
        # A 3-segment LUT against the exact sigmoid: held to the op's own row of the accuracy table.
        assert_against_contract(mathop, formats, dest_acc, golden_tensor, res_tensor)
        return
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


@pytest.mark.quasar
@parametrize(
    **flat_axes(SRCS_UNARY_FLAT_NAMES, _combinations(SRCS_UNARY_ALGEBRAIC_OPS))
)
def test_isolate_sfpu_srcs_unary_algebraic_quasar(
    mathop, formats, dest_acc, input_dimensions
):
    _run_srcs_unary(mathop, formats, dest_acc, input_dimensions)


@pytest.mark.quasar
@parametrize(
    **flat_axes(SRCS_UNARY_FLAT_NAMES, _combinations(SRCS_UNARY_TRANSCENDENTAL_OPS))
)
def test_isolate_sfpu_srcs_unary_transcendental_quasar(
    mathop, formats, dest_acc, input_dimensions
):
    _run_srcs_unary(mathop, formats, dest_acc, input_dimensions)


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        SRCS_UNARY_FLAT_NAMES,
        _combinations(SRCS_UNARY_VALUE_OPS, input_dimensions=(32, 32)),
    )
)
def test_isolate_sfpu_srcs_unary_values_quasar(
    mathop, formats, dest_acc, input_dimensions
):
    """Ops that take run-time values (clamp bounds, a slope, a threshold, a scalar, ...), one tile."""
    _run_srcs_unary(mathop, formats, dest_acc, input_dimensions)


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        SRCS_UNARY_FLAT_NAMES,
        _combinations(SRCS_UNARY_SINGLE_TILE_OPS, input_dimensions=(32, 32)),
    )
)
def test_isolate_sfpu_srcs_unary_single_tile_quasar(
    mathop, formats, dest_acc, input_dimensions
):
    _run_srcs_unary(mathop, formats, dest_acc, input_dimensions)


# Int32 SrcS slices. Unpacker 2 and packer 1 move the Int32 words of L1 as they are: two's complement here
# (twos_complement=True), as a DFB holds them, so the references are plain integer math. Ranges keep every input
# and result away from INT_MIN.
SRCS_INT32_SHIFT = (
    3  # unary_op_values<left_shift / right_shift> in sfpu_operations_quasar.h
)
SRCS_COMP_UNARY_INT_SCALAR = (
    5  # kSrcsCompUnaryIntScalar in sfpu_srcs_operations_quasar.h
)
_INT30 = 2**30

# (id, op, (low, high) of the inputs, exact reference)
SRCS_UNARY_INT32_CASES = [
    ("abs", MathOperation.AbsInt32, (-_INT30, _INT30), abs),
    ("neg", MathOperation.Neg, (-_INT30, _INT30), lambda x: -x),
    ("identity", MathOperation.Identity, (-_INT30, _INT30), lambda x: x),
    ("bitwise_not", MathOperation.BitwiseNot, (-_INT30, _INT30), lambda x: ~x),
    (
        "bitwise_and",
        MathOperation.UnaryBitwiseAnd,
        (-_INT30, _INT30),
        lambda x: x & UNARY_BITWISE_SCALAR,
    ),
    (
        "bitwise_or",
        MathOperation.UnaryBitwiseOr,
        (-_INT30, _INT30),
        lambda x: x | UNARY_BITWISE_SCALAR,
    ),
    (
        "bitwise_xor",
        MathOperation.UnaryBitwiseXor,
        (-_INT30, _INT30),
        lambda x: x ^ UNARY_BITWISE_SCALAR,
    ),
    # No bit leaves the word.
    (
        "left_shift",
        MathOperation.LeftShift,
        (-(2**20), 2**20),
        lambda x: x << SRCS_INT32_SHIFT,
    ),
    (
        "right_shift",
        MathOperation.RightShift,
        (-_INT30, _INT30),
        lambda x: x >> SRCS_INT32_SHIFT,
    ),
    (
        "rsub_scalar",
        MathOperation.RsubScalarInt32,
        (0, _INT30),
        lambda x: RSUB_INT32_SCALAR - x,
    ),
    # A narrow range, so the tie is common.
    ("eqz", MathOperation.EqualZero, (-4, 4), lambda x: int(x == 0)),
    ("nez", MathOperation.NotEqualZero, (-4, 4), lambda x: int(x != 0)),
    ("ltz", MathOperation.LessThanZero, (-4, 4), lambda x: int(x < 0)),
    ("gtz", MathOperation.GreaterThanZero, (-4, 4), lambda x: int(x > 0)),
    ("lez", MathOperation.LessThanEqualZero, (-4, 4), lambda x: int(x <= 0)),
    ("gez", MathOperation.GreaterThanEqualZero, (-4, 4), lambda x: int(x >= 0)),
    (
        "unary_eq",
        MathOperation.UnaryEq,
        (0, 10),
        lambda x: int(x == SRCS_COMP_UNARY_INT_SCALAR),
    ),
    (
        "unary_ne",
        MathOperation.UnaryNe,
        (0, 10),
        lambda x: int(x != SRCS_COMP_UNARY_INT_SCALAR),
    ),
]

SRCS_INT32_FORMATS = input_output_formats([DataFormat.Int32], same=True)


def _run_srcs_unary_exact(mathop, formats, dest_acc, src_A, golden_tensor):
    """Run one tile of src_A through the op on SrcS and compare with an exact golden."""
    tile_cnt_A = 1
    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_srcs_unary_quasar_test.cpp",
        formats,
        templates=[MATH_OP(mathop=mathop)],
        runtimes=[TILE_COUNT(tile_cnt_A)],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_A,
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

    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=format_dict[formats.output_format])
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


def _int32_stimuli(low, high):
    torch.manual_seed(42)
    spec = StimuliSpec.uniform(low=float(low), high=float(high))
    src_A, _, _, _ = generate_stimuli(
        stimuli_format_A=DataFormat.Int32,
        input_dimensions_A=[32, 32],
        stimuli_format_B=DataFormat.Int32,
        input_dimensions_B=[32, 32],
        spec_A=spec,
        spec_B=spec,
    )
    return src_A


@pytest.mark.quasar
@parametrize(
    case=[case[0] for case in SRCS_UNARY_INT32_CASES],
    **flat_axes(
        ("formats", "dest_acc"),
        generate_quasar_srcs_format_dest_acc_combinations(SRCS_INT32_FORMATS),
    ),
)
def test_isolate_sfpu_srcs_unary_int32_quasar(case, formats, dest_acc):
    """Int32 y = op(x) on the SrcS path, one tile, against an exact integer reference."""
    mathop, (low, high), reference = next(
        c[1:] for c in SRCS_UNARY_INT32_CASES if c[0] == case
    )
    src_A = _int32_stimuli(low, high)
    golden_tensor = torch.tensor(
        [reference(int(x)) for x in src_A.flatten()], dtype=torch.int32
    )
    _run_srcs_unary_exact(mathop, formats, dest_acc, src_A, golden_tensor)


# 2**24: every Int32 below it is a Float32 exactly, and every integer-valued Float32 below it is an Int32.
SRCS_TYPECAST_RANGE = 2**24


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        ("formats", "dest_acc"),
        generate_quasar_srcs_format_dest_acc_combinations(
            [InputOutputFormat(DataFormat.Int32, DataFormat.Float32)]
        ),
    )
)
def test_isolate_sfpu_srcs_typecast_int32_to_fp32_quasar(formats, dest_acc):
    """Float32 y = float(x) of an Int32 SrcS slice (op::Typecast to Float32), one tile."""
    src_A = _int32_stimuli(-SRCS_TYPECAST_RANGE, SRCS_TYPECAST_RANGE)
    _run_srcs_unary_exact(
        MathOperation.Typecast, formats, dest_acc, src_A, src_A.to(torch.float32)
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
def test_isolate_sfpu_srcs_typecast_fp32_to_int32_quasar(formats, dest_acc):
    """Int32 y = int(x) of a Float32 SrcS slice (op::Typecast to two's-complement Int32), one tile."""
    # Integer-valued floats: no rounding to decide.
    src_A = _int32_stimuli(-SRCS_TYPECAST_RANGE, SRCS_TYPECAST_RANGE).to(torch.float32)
    _run_srcs_unary_exact(
        MathOperation.Typecast, formats, dest_acc, src_A, src_A.to(torch.int32)
    )
