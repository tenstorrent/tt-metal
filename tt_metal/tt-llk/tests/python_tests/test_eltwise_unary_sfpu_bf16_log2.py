# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The generated BF16 log2 kernel over every finite BF16 value (helpers/bf16_sweep.py)."""

import pytest
import test_eltwise_unary_sfpu as _unary
import torch
from helpers import ulp_sweep
from helpers.bf16_sweep import bf16_exhaustive_sweep, replaced_instance_params
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    UnarySFPUGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    DestSync,
    FastMode,
    MathOperation,
)
from helpers.param_config import build_param_id

# (operation, approximation mode of the replaced instance, max ULP); max ULP 0 is an exact fit.
_BF16_EXHAUSTIVE_OPS = [
    (MathOperation.LogWithBase, ApproximationMode.No, 1),
]
# Boards where the op keeps its stock kernel, which this sweep does not test.
_BF16_STOCK_BOARDS = {}
# Per board, the word stored at each special input class where the kernel returns stock's result.
_BF16_STOCK_SPECIALS = {}

# The kernel's error in BF16 steps from the exact result stays under this. It is tighter than the sweep's whole
# steps from the rounded golden, which a store that truncates instead of rounding can stay within.
_BF16_MAX_PURE_ULP = 0.65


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


# The (approximation, fast mode) instances the BF16 kernel replaces with FP32 DEST off.
_BF16_REPLACED_INSTANCES = {
    MathOperation.LogWithBase: (
        (ApproximationMode.No, FastMode.No),
        (ApproximationMode.No, FastMode.Yes),
        (ApproximationMode.Yes, FastMode.No),
        (ApproximationMode.Yes, FastMode.Yes),
    ),
}
_BF16_SETUP_PARAMS = replaced_instance_params(_unary, _BF16_REPLACED_INSTANCES)
# The stock sweep builds FastMode.Yes only for its SUPPORTED_FAST_MODE_OPS. This kernel's gate reads no fast-mode
# term, so its FastMode.Yes instances run on the FastMode.No parameters.
_BF16_SETUP_PARAMS += [
    (*params[:3], FastMode.Yes, *params[4:])
    for params in _BF16_SETUP_PARAMS
    if (params[1], FastMode.Yes) in _BF16_REPLACED_INSTANCES[params[2]]
]


# The stock test's own DEST sync axis (test_eltwise_unary_sfpu's dest_sync parametrize).
@pytest.mark.parametrize("dest_sync", [DestSync.Half])
@pytest.mark.parametrize(
    ",".join(_unary._UNARY_SWEEP_ARGNAMES),
    _BF16_SETUP_PARAMS,
    ids=[build_param_id(_unary._UNARY_SWEEP_ARGNAMES, p) for p in _BF16_SETUP_PARAMS],
)
def test_eltwise_unary_sfpu_bf16_replaced_instances(
    formats, approx_mode, mathop, fast_mode, dest_acc, input_dimensions, dest_sync
):
    """Every instance the BF16 kernel replaces, on BF16 and FP32 data, against the sweep's golden."""
    _unary.test_eltwise_unary_sfpu(
        formats, approx_mode, mathop, fast_mode, dest_acc, input_dimensions, dest_sync
    )
