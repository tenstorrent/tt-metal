# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_avg_pool2d — Phase 0 contract (immutable spec).

Phase 0: entry avg_pool2d, bfloat16 input and output, ROW_MAJOR or TILE input, ROW_MAJOR output,
DRAM or L1 interleaved, input form "flat" ([1, 1, N*H*W, C]) or "nhwc" ([N, H, W, C]), every
window geometry. Regimes pinned here (op_design.md -> Regimes):
  - R1_window       : every non-global geometry (overlap, padding, ceil, override, narrow C)
  - R1 capped runs  : L1_CB_BUDGET monkeypatched down so the open-accumulator set must be capped
  - R2_global       : kernel == (H, W), no padding; RM and TILE input, H*W % 32 != 0 (straddle)
Accuracy gate: the golden suite's own limits (eval/golden_tests/gen_avg_pool2d/helpers.TOLERANCES).
"""

import pytest
import torch
import torch.nn.functional as F
import ttnn

from ttnn.operations.gen_avg_pool2d import gen_avg_pool2d
from eval.golden_tests.gen_avg_pool2d.helpers import TOLERANCES


def _reference(x_nhwc, kernel, stride, pad, ceil_mode, count_include_pad, divisor_override):
    xc = x_nhwc.to(torch.float32).permute(0, 3, 1, 2)
    y = F.avg_pool2d(
        xc,
        kernel,
        stride,
        pad,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )
    return y.permute(0, 2, 3, 1)  # NHWC


def _pcc(a, b):
    a = a.flatten().to(torch.float64)
    b = b.flatten().to(torch.float64)
    if torch.equal(a, b):
        return 1.0
    a = a - a.mean()
    b = b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else 0.0


def _check(out, expected):
    pcc_min, rtol, atol_share = TOLERANCES[ttnn.bfloat16]
    N, Ho, Wo, C = expected.shape
    shape = tuple(int(s) for s in out.shape)
    assert shape in [(1, 1, N * Ho * Wo, C), (N, Ho, Wo, C)], f"shape {shape}"
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    got = ttnn.to_torch(out).to(torch.float32).reshape(N, Ho, Wo, C)
    assert torch.isfinite(got).all(), "non-finite output"
    pcc = _pcc(got, expected)
    atol = max(atol_share * float(expected.abs().max()), 1e-6)
    assert pcc >= pcc_min, f"PCC {pcc:.6f} < {pcc_min}"
    assert torch.allclose(
        got, expected, rtol=rtol, atol=atol
    ), f"allclose failed: max abs diff {float((got - expected).abs().max()):.4e}, atol {atol:.4e}"


def _make_input(device, x_nhwc, layout, form, memory_config):
    N, H, W, C = x_nhwc.shape
    t = x_nhwc.reshape(1, 1, N * H * W, C) if form == "flat" else x_nhwc
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config)


def _run(
    device,
    shape,
    kernel,
    stride,
    pad,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    form="flat",
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    torch.manual_seed(42)
    N, H, W, C = shape
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16).to(torch.float32)  # values the device stores
    expected = _reference(x, kernel, stride, pad, ceil_mode, count_include_pad, divisor_override)
    tin = _make_input(device, x, layout, form, memory_config)
    out = gen_avg_pool2d(
        tin,
        N,
        H,
        W,
        C,
        list(kernel),
        list(stride),
        list(pad),
        ceil_mode,
        count_include_pad,
        divisor_override,
        dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    _check(out, expected)


# (shape NHWC, kernel, stride, pad (h, w), ceil_mode, count_include_pad, divisor_override)
WINDOW_CASES = [
    pytest.param((1, 2, 2, 32), (2, 2), (2, 2), (0, 0), False, True, None, id="single_tile_2x2"),
    pytest.param((1, 64, 64, 64), (3, 3), (2, 2), (1, 1), True, True, None, id="multi_tile_3x3s2_ceil"),
    pytest.param((1, 20, 36, 40), (3, 5), (1, 2), (1, 2), False, False, None, id="nonsquare_unalignedC_excl_pad"),
    pytest.param((3, 16, 12, 96), (2, 3), (2, 1), (0, 0), False, True, 5, id="multibatch_override"),
    pytest.param((1, 12, 12, 1), (7, 7), (2, 2), (1, 1), False, False, None, id="narrowC1_7x7s2"),
    pytest.param((2, 10, 10, 290), (9, 9), (1, 1), (1, 1), False, False, None, id="C290_9x9_overlap"),
    pytest.param((1, 48, 48, 320), (36, 36), (2, 2), (1, 1), False, False, None, id="large_window_36x36"),
    pytest.param((1, 47, 47, 64), (9, 9), (2, 2), (1, 1), True, False, None, id="ceil_excl_odd"),
    pytest.param((1, 64, 256, 64), (8, 8), (8, 8), (0, 0), False, True, None, id="disjoint_8x8"),
    pytest.param((1, 1, 1, 512), (1, 1), (1, 1), (0, 0), False, True, None, id="kernel_1x1"),
]


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm_in", "tile_in"])
@pytest.mark.parametrize("shape,kernel,stride,pad,ceil_mode,cip,div", WINDOW_CASES)
def test_window(device, shape, kernel, stride, pad, ceil_mode, cip, div, layout):
    _run(device, shape, kernel, stride, pad, ceil_mode, cip, div, layout=layout)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm_in", "tile_in"])
@pytest.mark.parametrize(
    "form,memory_config",
    [("nhwc", ttnn.DRAM_MEMORY_CONFIG), ("flat", ttnn.L1_MEMORY_CONFIG), ("nhwc", ttnn.L1_MEMORY_CONFIG)],
    ids=["nhwc_dram", "flat_l1", "nhwc_l1"],
)
def test_forms_and_placement(device, form, memory_config, layout):
    _run(
        device,
        (2, 28, 28, 64),
        (3, 3),
        (2, 2),
        (1, 1),
        False,
        True,
        None,
        layout=layout,
        form=form,
        memory_config=memory_config,
    )


# Global window (R2): kernel == (H, W), no padding. H*W % 32 != 0 exercises TILE straddle masking.
GLOBAL_CASES = [
    pytest.param((2, 7, 9, 64), ttnn.DRAM_MEMORY_CONFIG, id="2x7x9x64_dram"),
    pytest.param((1, 8, 16, 256), ttnn.L1_MEMORY_CONFIG, id="1x8x16x256_l1"),
    pytest.param((5, 13, 11, 8), ttnn.DRAM_MEMORY_CONFIG, id="5x13x11x8_narrow"),
    pytest.param((1, 32, 64, 2048), ttnn.L1_MEMORY_CONFIG, id="aspp_1x32x64x2048_l1"),
]


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm_in", "tile_in"])
@pytest.mark.parametrize("shape,memory_config", GLOBAL_CASES)
def test_global_window(device, shape, memory_config, layout):
    N, H, W, C = shape
    _run(device, shape, (H, W), (1, 1), (0, 0), layout=layout, memory_config=memory_config)


def test_capped_runs_regime(device, monkeypatch):
    """R1 with the open-accumulator set capped by L1 (op_design: 'R1_window, capped runs')."""
    from ttnn.operations.gen_avg_pool2d import gen_avg_pool2d_program_descriptor as pd

    monkeypatch.setattr(pd, "L1_CB_BUDGET", 48 * 1024)
    _run(device, (1, 1235, 4, 32), (36, 3), (1, 1), (0, 0), False, True, None)


@pytest.mark.parametrize(
    "kernel,stride,pad,match",
    [
        ((3, 3), (0, 1), (1, 1), "Stride must be greater than 0"),
        ((3, 3), (1, 1), (2, 2), "should not exceed half of kernel size"),
        ((40, 3), (1, 1), (1, 1), "cannot exceed padded input size"),
    ],
    ids=["zero_stride", "pad_over_half", "kernel_too_big"],
)
def test_refusals(device, expect_error, kernel, stride, pad, match):
    x = torch.randn(1, 16, 16, 32)
    tin = _make_input(device, x, ttnn.ROW_MAJOR_LAYOUT, "flat", ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(RuntimeError, match):
        gen_avg_pool2d(tin, 1, 16, 16, 32, list(kernel), list(stride), list(pad))
