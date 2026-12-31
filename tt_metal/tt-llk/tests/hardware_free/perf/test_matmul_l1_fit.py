# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests of the matmul L1 fit check and the template-only LOOP_FACTOR."""

from helpers.format_config import DataFormat, InputOutputFormat
from helpers.matmul_sweep import matmul_fits_l1
from helpers.param_config import input_output_formats
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    RuntimeParameter,
    TemplateParameter,
)

FLOAT16_B = input_output_formats([DataFormat.Float16_b])[0]


def test_small_matmul_fits_l1():
    assert matmul_fits_l1(FLOAT16_B, 2, 3, 4)


def test_long_k_matmul_that_fits_l1():
    assert matmul_fits_l1(FLOAT16_B, 1, 8, 32)


def test_matmul_too_large_for_l1_does_not_fit():
    assert not matmul_fits_l1(FLOAT16_B, 8, 8, 64)


def test_mixed_operand_b_format_controls_l1_fit():
    mixed = InputOutputFormat(
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        input_format_B=DataFormat.Bfp4_b,
    )
    assert matmul_fits_l1(mixed, 1, 16, 64), "Bfp4_b operand B should fit"
    assert not matmul_fits_l1(
        FLOAT16_B, 1, 16, 64
    ), "Float16_b operand B should exceed L1"


def test_loop_factor_is_a_template_parameter_only():
    param = LOOP_FACTOR(7)
    assert isinstance(param, TemplateParameter)
    assert not isinstance(param, RuntimeParameter)
    assert param.convert_to_cpp() == "constexpr std::uint32_t LOOP_FACTOR = 7;"
