# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: HEIGHT_SHARDED placement + reflect / replicate / circular padding.

Every case goes through the golden suite's own runner (same tensor construction via
auto_shard_config, same torch reference with F.pad(mode=...), same tolerance table).

Padding modes run on every gather path: interleaved R1 window (bank-run fill), interleaved R2
direct (forced), TILE input (R12 untilize-fed window), and the HEIGHT / BLOCK / WIDTH shard
gathers. The geometries have asymmetric pads and many small HEIGHT shards, so a circular wrap /
reflection reads a pixel from a non-neighbour shard.
"""

import os

import pytest
import ttnn

from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

_BF16, _BF8, _F32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

# geometry: (input_shape, C_out, kernel, stride, padding, dilation, groups)
_GA = ((1, 12, 40, 32), 32, (3, 3), (1, 1), (2, 1, 1, 2), (1, 1), 1)  # asymmetric pads, W = 40
_GS = ((2, 10, 14, 24), 40, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1)  # strided, 2 images, C_in unaligned
_GD = ((1, 9, 11, 16), 16, (3, 3), (1, 1), (2, 2, 2, 2), (2, 2), 1)  # dilated, pad 2

MODES = ["reflect", "replicate", "circular"]

# (id, memory_layout, layout, force_direct)
PATHS = [
    ("interleaved_window", _ML.INTERLEAVED, _RM, False),
    ("interleaved_direct", _ML.INTERLEAVED, _RM, True),
    ("interleaved_tile", _ML.INTERLEAVED, _TILE, False),
    ("height_rm", _ML.HEIGHT_SHARDED, _RM, False),
    ("height_tile", _ML.HEIGHT_SHARDED, _TILE, False),
    ("block_rm", _ML.BLOCK_SHARDED, _RM, False),
    ("block_tile", _ML.BLOCK_SHARDED, _TILE, False),
    ("width_rm", _ML.WIDTH_SHARDED, _RM, False),
]


def _axes(memory_layout, layout, padding_mode, dtype=_BF16, out_layout=None, bias="with_bias", act="none"):
    return dict(
        dtype=dtype,
        weight_dtype=_BF16 if dtype != _F32 else _F32,
        output_dtype=dtype,
        layout=layout,
        output_layout=out_layout or layout,
        memory_layout=memory_layout,
        fp32_dest_acc_en=True,
        bias_mode=bias,
        padding_mode=padding_mode,
        activation=act,
    )


@pytest.mark.parametrize("geometry", [_GA, _GS, _GD], ids=["asym", "strided", "dilated"])
@pytest.mark.parametrize("path_id,memory_layout,layout,force_direct", PATHS, ids=[p[0] for p in PATHS])
@pytest.mark.parametrize("padding_mode", MODES)
def test_padding_modes(device, monkeypatch, padding_mode, path_id, memory_layout, layout, force_direct, geometry):
    if force_direct:
        monkeypatch.setenv("TT_CONV2D_NHWC_FORCE_REGIME", "direct")
    run_conv2d_nhwc(
        geometry,
        device=device,
        extras={"math_fidelity": _MF.HiFi4},
        **_axes(memory_layout, layout, padding_mode),
    )


# HEIGHT_SHARDED zero-padding forms beyond the golden cells: halo across shard boundaries with
# fp32, TILE bf8 + relu (Panoptic form), grouped, and a pointwise shard.
HEIGHT_CASES = [
    ("halo_f32", ((1, 16, 32, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1), _F32, _RM, None, "with_bias", "none"),
    (
        "tile_bf8_relu",
        ((1, 16, 64, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        _BF8,
        _TILE,
        None,
        "no_bias",
        "relu",
    ),
    ("grouped", ((1, 8, 8, 72), 72, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 3), _BF16, _RM, None, "with_bias", "none"),
    (
        "pointwise_rm_to_tile",
        ((2, 8, 20, 96), 40, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _RM,
        _TILE,
        "no_bias",
        "none",
    ),
]


@pytest.mark.parametrize("case", HEIGHT_CASES, ids=[c[0] for c in HEIGHT_CASES])
def test_height_sharded(device, case):
    _, geometry, dtype, layout, out_layout, bias, act = case
    fidelity = _MF.LoFi if dtype == _BF8 else _MF.HiFi4
    run_conv2d_nhwc(
        geometry,
        device=device,
        extras={"math_fidelity": fidelity},
        **_axes(_ML.HEIGHT_SHARDED, layout, "zeros", dtype=dtype, out_layout=out_layout, bias=bias, act=act),
    )


# Env-gated placement perf probe (run under scripts/run_safe_pytest.sh --profile): the golden HEIGHT
# perf shapes on HEIGHT_SHARDED vs DRAM interleaved, to price the HEIGHT gather against the
# interleaved bank-run window fill.
_PERF = [
    ("c002", ((1, 130, 256, 256), 512, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1), _BF16, _RM, "none", _MF.HiFi4),
    ("c006", ((1, 130, 256, 256), 256, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1), _BF16, _RM, "none", _MF.HiFi4),
    ("c008", ((1, 128, 256, 256), 256, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1), _BF8, _TILE, "relu", _MF.LoFi),
    ("c009", ((1, 256, 512, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1), _BF8, _TILE, "relu", _MF.LoFi),
]


@pytest.mark.skipif(not os.environ.get("CONV2D_NHWC_PERF_PROBE"), reason="perf probe (CONV2D_NHWC_PERF_PROBE=1)")
@pytest.mark.parametrize("memory_layout", [_ML.HEIGHT_SHARDED, _ML.INTERLEAVED], ids=["height", "interleaved"])
@pytest.mark.parametrize("case", _PERF, ids=[c[0] for c in _PERF])
def test_height_perf_probe(device, case, memory_layout):
    _, geometry, dtype, layout, act, fidelity = case
    axes = _axes(memory_layout, layout, "zeros", dtype=dtype, bias="no_bias", act=act)
    axes["weight_dtype"] = dtype
    run_conv2d_nhwc(geometry, device=device, extras={"math_fidelity": fidelity}, **axes)
