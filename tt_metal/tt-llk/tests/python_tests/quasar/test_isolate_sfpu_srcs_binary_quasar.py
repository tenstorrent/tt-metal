# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Isolated binary SFPU ops on SrcS: UNPACK2 (UNP_S) x2 -> SrcS -> SFPU -> PACK1 -> L1.
No MATH kernel. One kernel source serves every float op that has a SrcS op type; the op is a template parameter.
"""

import math

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import BinarySFPUGolden, get_golden_generator
from helpers.llk_params import MathOperation
from helpers.param_config import (
    flat_axes,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    MATH_OP,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
)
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
]


def _magnitude_cap(mathop, data_format):
    """Largest operand magnitude that keeps the op's result inside data_format."""
    elem_max = format_elem_max(data_format)
    if mathop == MathOperation.SfpuElwmul:
        return math.sqrt(elem_max) * PRODUCT_RANGE_SAFETY_FACTOR
    if mathop == MathOperation.SfpuAtan2:
        return ATAN2_INPUT_RANGE
    return elem_max * SUM_RANGE_SAFETY_FACTOR


@pytest.mark.quasar
@parametrize(**flat_axes(SRCS_BINARY_FLAT_NAMES, SRCS_BINARY_COMBINATIONS))
def test_isolate_sfpu_srcs_binary_quasar(mathop, formats, dest_acc, input_dimensions):
    """out = op(in0, in1) on the SrcS path, for every float binary op that has a SrcS op type."""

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

    num_faces = 4

    # SrcS path is untilized, so skip_tilize=True; A and B are concatenated and indexed by tile offset.
    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_tensor = generate_golden(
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

    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_srcs_binary_quasar_test.cpp",
        formats,
        templates=[MATH_OP(mathop=mathop)],
        runtimes=[
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(),
        ],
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
