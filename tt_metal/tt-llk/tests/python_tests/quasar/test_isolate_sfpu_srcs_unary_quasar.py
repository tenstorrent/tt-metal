# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Isolated unary SFPU ops on SrcS: UNPACK2 (UNP_S) -> SrcS -> SFPU -> PACK1 -> L1.
No MATH kernel. One kernel source serves every op mapped in sfpu_srcs_operations_quasar.h; the op is a template
parameter.
"""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import UnarySFPUGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathOperation
from helpers.param_config import (
    flat_axes,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    parametrize,
    runtime,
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
    MathOperation.Hardsigmoid,
    MathOperation.Identity,
    MathOperation.Mish,
    MathOperation.Neg,
    MathOperation.Reciprocal,
    MathOperation.Rsqrt,
    MathOperation.Sign,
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
    MathOperation.Erfc,
    MathOperation.Exp2,
    MathOperation.Expm1,
    MathOperation.I1,
    MathOperation.Lgamma,
    MathOperation.Log,
    MathOperation.Sigmoid,
    MathOperation.Silu,
    MathOperation.Sin,
    MathOperation.Sinh,
    MathOperation.TanhDerivative,
    MathOperation.Tanhshrink,
]

# Narrower than the op's domain: the suite tolerance has no verdict on the infinities at |x| = 1.
SRCS_UNARY_INPUT_RANGES = {MathOperation.Atanh: (-0.9, 0.9)}

# The UNP_S MX decode port does not depend on the op; the square and add SrcS tests cover it.
SRCS_UNARY_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

SRCS_UNARY_FLAT_NAMES = ("mathop", "formats", "dest_acc", "input_dimensions")


def _combinations(mathops):
    # Four tiles: the single-tile case is covered by the square SrcS test.
    return [
        (mathop, fmt, dest_acc, runtime([64, 64]))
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
    if mathop in SRCS_UNARY_INPUT_RANGES:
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
