# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 10a: the dilation-compact window (narrow blocks whose taps share no pixels; the window holds the
kH x kW tap spans, window row r <-> image row ih_base + r*d_h, column c <-> iw_base + (c / span)*d_w + c % span).

Forced (TT_GEN_CONV2D_FORCE_COMPACT) on every window fill path: RM interleaved (bank-run staging), TILE input
(writer reads + untilize + placement), and the HEIGHT / BLOCK / WIDTH shard gathers, under every padding mode;
plus the Panoptic ASPP shapes it exists for (2048 channels, dilation 12 / 18), which no other plan fits.
"""

import pytest
import ttnn

from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

_BF16, _BF8 = ttnn.bfloat16, ttnn.bfloat8_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

# geometry: (input_shape, C_out, kernel, stride, padding, dilation, groups)
_GD = ((1, 9, 11, 16), 16, (3, 3), (1, 1), (2, 2, 2, 2), (2, 2), 1)  # dilation 2: two-column blocks
_GS = ((2, 10, 14, 24), 40, (3, 3), (2, 2), (3, 2, 3, 2), (3, 3), 1)  # strided, 2 images, C_in unaligned
_GA = ((1, 12, 40, 32), 32, (3, 3), (1, 1), (2, 1, 4, 3), (2, 4), 1)  # asymmetric dilation and pads
_GW = ((1, 8, 20, 96), 64, (3, 3), (1, 1), (5, 5, 5, 5), (5, 5), 1)  # several channel tiles, taps off-image

PATHS = [
    ("interleaved_rm", _ML.INTERLEAVED, _RM),
    ("interleaved_tile", _ML.INTERLEAVED, _TILE),
    ("height_rm", _ML.HEIGHT_SHARDED, _RM),
    ("height_tile", _ML.HEIGHT_SHARDED, _TILE),
    ("block_rm", _ML.BLOCK_SHARDED, _RM),
    ("block_tile", _ML.BLOCK_SHARDED, _TILE),
    ("width_rm", _ML.WIDTH_SHARDED, _RM),
]


def _axes(memory_layout, layout, padding_mode, dtype=_BF16, out_layout=_RM):
    # ROW_MAJOR output: narrow blocks of a 4-D TILE output with W_out % 32 != 0 only take whole-tile widths,
    # which a compact window (block span <= dilation) never has; TILE output is covered by the W_out-64 cases.
    return dict(
        dtype=dtype,
        weight_dtype=_BF16,
        output_dtype=dtype,
        layout=layout,
        output_layout=out_layout,
        memory_layout=memory_layout,
        fp32_dest_acc_en=True,
        bias_mode="with_bias",
        padding_mode=padding_mode,
        activation="none",
    )


@pytest.mark.parametrize("geometry", [_GD, _GS, _GA, _GW], ids=["d2", "strided_d3", "asym_d2x4", "wide_d5"])
@pytest.mark.parametrize("path_id,memory_layout,layout", PATHS, ids=[p[0] for p in PATHS])
def test_compact_window_zeros(device, monkeypatch, path_id, memory_layout, layout, geometry):
    import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

    monkeypatch.setenv(pd.FORCE_COMPACT_ENV, "1")
    run_gen_conv2d(
        geometry, device=device, extras={"math_fidelity": _MF.HiFi4}, **_axes(memory_layout, layout, "zeros")
    )


@pytest.mark.parametrize("path_id,memory_layout,layout", PATHS, ids=[p[0] for p in PATHS])
@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_compact_window_padding_modes(device, monkeypatch, padding_mode, path_id, memory_layout, layout):
    import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

    monkeypatch.setenv(pd.FORCE_COMPACT_ENV, "1")
    run_gen_conv2d(
        _GD, device=device, extras={"math_fidelity": _MF.HiFi4}, **_axes(memory_layout, layout, padding_mode)
    )


# TILE output with W_out % 32 == 0 (the flat lead map stores the sub-tile blocks), bf8 like Panoptic.
_GT = ((1, 8, 64, 128), 64, (3, 3), (1, 1), (6, 6, 6, 6), (6, 6), 1)


@pytest.mark.parametrize("memory_layout", [_ML.INTERLEAVED, _ML.BLOCK_SHARDED], ids=["dram", "block"])
def test_compact_window_tile_out(device, monkeypatch, memory_layout):
    import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

    monkeypatch.setenv(pd.FORCE_COMPACT_ENV, "1")
    run_gen_conv2d(
        _GT,
        device=device,
        extras={"math_fidelity": _MF.LoFi},
        **_axes(memory_layout, _TILE, "zeros", dtype=_BF8, out_layout=_TILE),
    )


# Panoptic ASPP (tt-metal's test_conv2d_panoptic_110_cores, dilation 12 / 18): one output pixel's dilated
# window (25^2 / 37^2 slots of 4 KB) exceeds L1; the planner falls through to the compact window unforced.
@pytest.mark.parametrize("d", [12, 18])
def test_compact_window_panoptic_aspp(device, monkeypatch, d):
    import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

    seen = []
    orig = pd._program_descriptor

    def spy(g, *args, **kwargs):
        desc = orig(g, *args, **kwargs)
        seen.append(g.compact)
        return desc

    monkeypatch.setattr(pd, "_program_descriptor", spy)
    geometry = ((1, 32, 64, 2048), 256, (3, 3), (1, 1), (d, d, d, d), (d, d), 1)
    run_gen_conv2d(
        geometry,
        device=device,
        extras={"math_fidelity": _MF.LoFi},
        **_axes(_ML.BLOCK_SHARDED, _TILE, "zeros", dtype=_BF8, out_layout=_TILE),
    )
    assert seen and seen[-1], "the plan that ran is the dilation-compact window"
