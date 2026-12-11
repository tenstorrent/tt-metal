# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The generated BF16 celu kernel over every finite BF16 value (helpers/bf16_sweep.py)."""

import pytest
import torch
from helpers import ulp_sweep
from helpers.bf16_sweep import bf16_exhaustive_sweep
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    UnarySFPUGolden,
    get_golden_generator,
)
from helpers.llk_params import ApproximationMode, DestAccumulation, MathOperation

# (operation, approximation mode of the replaced instance, max ULP); max ULP 0 is an exact fit.
_BF16_EXHAUSTIVE_OPS = [
    (MathOperation.Celu, ApproximationMode.No, 0),
]
# Boards where the op keeps its stock kernel, which this sweep does not test.
_BF16_STOCK_BOARDS = {}
# Per board, the word stored at each special input class where the kernel returns stock's result.
_BF16_STOCK_SPECIALS = {
    MathOperation.Celu: {
        ChipArchitecture.BLACKHOLE: {"neg_nan": 0xBF80},
        ChipArchitecture.WORMHOLE: {"neg_nan": 0xBF80},
    },
}

# The kernel's error in BF16 steps from the exact result stays under this. It is tighter than the sweep's whole
# steps from the rounded golden, which a store that truncates instead of rounding can stay within.
_BF16_MAX_PURE_ULP = 0.5


@pytest.fixture
def swept(monkeypatch):
    """The lanes the sweep judges: each ulp_sweep.Swept its helper builds."""
    built = []
    stock = ulp_sweep.Swept

    def build(*args, **kwargs):
        built.append(stock(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(ulp_sweep, "Swept", build)
    return built


def _max_pure_ulp(mathop, lanes):
    """The judged lanes' largest distance from the exact result, in steps of the rounded golden."""
    exact = get_golden_generator(UnarySFPUGolden)(
        mathop,
        lanes.src,
        DataFormat.Float32,
        DestAccumulation.Yes,
        lanes.input_format,
        [TILE_DIMENSIONS[0], lanes.src.numel() // TILE_DIMENSIONS[0]],
    ).double()
    rounded, result = lanes.golden.double(), lanes.result.double()
    step = torch.ldexp(torch.ones_like(rounded), torch.frexp(rounded)[1] - 8)
    judged = (
        lanes.measurable
        & torch.isfinite(exact)
        & torch.isfinite(result)
        & (rounded != 0)
    )
    return float(((result - exact).abs() / step)[judged].max())


@pytest.mark.parametrize("mathop,approx_mode,max_ulp", _BF16_EXHAUSTIVE_OPS)
def test_eltwise_unary_sfpu_bf16_exhaustive(swept, mathop, approx_mode, max_ulp):
    bf16_exhaustive_sweep(
        mathop,
        approx_mode,
        max_ulp,
        _BF16_EXHAUSTIVE_OPS,
        _BF16_STOCK_BOARDS,
        _BF16_STOCK_SPECIALS,
    )
    (lanes,) = swept
    worst = _max_pure_ulp(mathop, lanes)
    assert (
        worst <= _BF16_MAX_PURE_ULP
    ), f"{mathop.name}: max pure ULP {worst:.4f} over the {_BF16_MAX_PURE_ULP} bound"
