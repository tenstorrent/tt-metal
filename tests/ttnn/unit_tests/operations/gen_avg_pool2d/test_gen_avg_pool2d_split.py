# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5 — R2_split (one image's positions over P cores + unicast / semaphore combine), trimmed TILE reads
(tile padding never read) and the parked bank-affine channel blocks.

Each case pins the program-descriptor knobs it exercises (monkeypatched module constants), so the split / layout
it covers is reached whatever the cost model would pick; gated with the golden suite's own runner.
"""

import pytest
import torch
import ttnn

import ttnn.operations.gen_avg_pool2d.gen_avg_pool2d_program_descriptor as pd
from eval.golden_tests.gen_avg_pool2d.helpers import run_gen_avg_pool2d
from eval.golden_tests.gen_avg_pool2d.axes import global_geometry

_BF16, _BF8 = ttnn.bfloat16, ttnn.bfloat8_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_I = ttnn.TensorMemoryLayout.INTERLEAVED
_DRAM, _L1 = ttnn.BufferType.DRAM, ttnn.BufferType.L1


def _avg_global(shape):
    N, H, W, C = shape
    return (shape, (H, W), (1, 1), (0, 0, 0, 0), False, True, None)


_FORCE = {"SPLIT_COST_FIXED_NS": -(10**9)}  # any feasible split beats plain R2

CASES = [
    # (id, inputs, entry, dtype, layout, out_dtype, out_layout, buffer_type, form, knobs, extras)
    # RM groups split over parts, RM output (001's path), wide C_t
    (
        "rm_rm_ct4",
        _avg_global((1, 16, 24, 256)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _L1,
        "flat",
        {"R2_SPLIT_CT": 4},
        {},
    ),
    # RM input, C % 32 != 0 (pad lanes), block-float TILE output, global entry, ragged last group
    (
        "rm_bf8out",
        global_geometry((2, 37, 29, 40)),
        "global_avg_pool2d",
        _BF16,
        _RM,
        _BF8,
        _TILE,
        _DRAM,
        "nhwc",
        {},
        {},
    ),
    # TILE nhwc (tile padding rows trimmed + zeroed in the same batch), split, P = 2 chunks per part
    (
        "tile_nhwc_split",
        global_geometry((2, 9, 50, 192)),
        "global_avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _TILE,
        _DRAM,
        "nhwc",
        {"R2_MIN_CHUNKS": 2},
        {},
    ),
    # TILE flat N = 1, H*W % 32 != 0 (trimmed last tile-row), split, RM output
    ("tile_flat_rmout", _avg_global((1, 13, 11, 96)), "avg_pool2d", _BF16, _TILE, _BF16, _RM, _DRAM, "flat", {}, {}),
    # TILE flat N > 1 with straddle tiles, RM output (leading foreign rows masked after the read), split
    ("tile_flat_straddle", _avg_global((3, 9, 7, 64)), "avg_pool2d", _BF16, _TILE, _BF16, _RM, _DRAM, "flat", {}, {}),
    # bfp8 TILE input, trimmed bfp8 face rows, bf16 DEST (fp32_dest_acc_en=False), split
    (
        "bf8_in_bf16_dest",
        global_geometry((1, 20, 44, 128)),
        "global_avg_pool2d",
        _BF8,
        _TILE,
        _BF16,
        _TILE,
        _DRAM,
        "nhwc",
        {},
        {"math_fidelity": ttnn.MathFidelity.LoFi, "fp32_dest_acc_en": False},
    ),
    # parked bank-affine channel blocks (Ct_total % banks == 0): one contiguous read per run of whole tile-rows
    (
        "bank_affine_tile",
        global_geometry((2, 6, 50, 256)),
        "global_avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _TILE,
        _DRAM,
        "nhwc",
        {"R2_BANK_AFFINE": True},
        {},
    ),
    (
        "bank_affine_rmout_split",
        _avg_global((1, 10, 50, 512)),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _RM,
        _DRAM,
        "flat",
        {"R2_BANK_AFFINE": True},
        {},
    ),
]


@pytest.mark.parametrize(
    "cid, inputs, entry, dtype, layout, out_dtype, out_layout, bt, form, knobs, extras",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_r2_split(
    device, monkeypatch, cid, inputs, entry, dtype, layout, out_dtype, out_layout, bt, form, knobs, extras
):
    for k, v in {**_FORCE, **knobs}.items():
        monkeypatch.setattr(pd, k, v)
    torch.manual_seed(0)
    run_gen_avg_pool2d(
        inputs,
        device=device,
        entry=entry,
        dtype=dtype,
        layout=layout,
        output_dtype=out_dtype,
        output_layout=out_layout,
        memory_layout=_I,
        buffer_type=bt,
        input_form=form,
        extras=extras,
    )
