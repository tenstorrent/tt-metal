# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The generated BF16 abs kernel over every finite BF16 value (helpers/bf16_sweep.py)."""

import re
from pathlib import Path

import pytest
from helpers.bf16_sweep import bf16_exhaustive_sweep
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.llk_params import ApproximationMode, MathOperation

# (operation, approximation mode of the replaced instance, max ULP); max ULP 0 is an exact fit.
_BF16_EXHAUSTIVE_OPS = [
    (MathOperation.Abs, ApproximationMode.No, 0),
]
# Boards where the op keeps its stock kernel, which this sweep does not test.
_BF16_STOCK_BOARDS = {}
# Per board, the word stored at each special input class where the kernel returns stock's result.
_BF16_STOCK_SPECIALS = {
    MathOperation.Abs: {
        ChipArchitecture.BLACKHOLE: {"neg_nan": 0xFF80},
        ChipArchitecture.WORMHOLE: {"neg_nan": 0xFF80},
    },
}


def _assert_abs_approximation_mode_is_unnamed():
    architecture_directory = {
        ChipArchitecture.BLACKHOLE: "blackhole",
        ChipArchitecture.WORMHOLE: "wormhole_b0",
    }.get(get_chip_architecture())
    if architecture_directory is None:
        return

    header = (
        Path(__file__).parents[4]
        / "tt_metal/hw/ckernels"
        / architecture_directory
        / "metal/llk_api/llk_sfpu/ckernel_sfpu_abs.h"
    )
    match = re.search(
        r"\btemplate\s*<(?P<parameters>[^;{}]*?)>\s*"
        r"(?:[\w:<>,&*]+\s+)*\bcalculate_abs\s*\(",
        header.read_text(),
        re.DOTALL,
    )
    assert match, f"Could not locate calculate_abs in {header}"
    named_parameters = re.sub(
        r"/\*.*?\*/", "", match.group("parameters"), flags=re.DOTALL
    )
    assert not re.search(
        r"\bAPPROXIMATION_MODE\b", named_parameters
    ), f"Unused calculate_abs template parameter APPROXIMATION_MODE is named in {header}"


@pytest.mark.parametrize("mathop,approx_mode,max_ulp", _BF16_EXHAUSTIVE_OPS)
def test_eltwise_unary_sfpu_bf16_exhaustive(mathop, approx_mode, max_ulp):
    _assert_abs_approximation_mode_is_unnamed()
    bf16_exhaustive_sweep(
        mathop,
        approx_mode,
        max_ulp,
        _BF16_EXHAUSTIVE_OPS,
        _BF16_STOCK_BOARDS,
        _BF16_STOCK_SPECIALS,
    )
