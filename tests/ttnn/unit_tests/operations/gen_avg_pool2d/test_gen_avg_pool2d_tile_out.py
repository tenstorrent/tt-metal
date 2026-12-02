# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1 — TILE output (direct / stream / R2), block-float numerics, global and adaptive entries.

Gated with the golden suite's own runner (eval/golden_tests/gen_avg_pool2d/helpers.run_gen_avg_pool2d).
"""

import pytest
import torch
import ttnn

from eval.golden_tests.gen_avg_pool2d.helpers import run_gen_avg_pool2d
from eval.golden_tests.gen_avg_pool2d.axes import adaptive_geometry, global_geometry

_BF16, _BF8, _BF4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_I = ttnn.TensorMemoryLayout.INTERLEAVED
_DRAM, _L1 = ttnn.BufferType.DRAM, ttnn.BufferType.L1


def _avg(shape, k, s, pad, ceil_mode=False, cip=True, div=None):
    return (shape, k, s, pad, ceil_mode, cip, div)


CASES = [
    # (id, inputs, entry, dtype, layout, out_dtype, out_layout, buffer_type, form)
    (
        "direct_2x2",
        _avg((1, 64, 64, 160), (2, 2), (2, 2), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _TILE,
        _DRAM,
        "flat",
    ),
    (
        "direct_bf8_tilein",
        _avg((2, 64, 128, 64), (3, 3), (2, 2), (1, 1, 1, 1)),
        "avg_pool2d",
        _BF8,
        _TILE,
        _BF8,
        _TILE,
        _DRAM,
        "flat",
    ),
    (
        "stream_020",
        _avg((1, 56, 56, 256), (7, 7), (2, 2), (1, 1, 1, 1), False, False, 5),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF8,
        _TILE,
        _L1,
        "flat",
    ),
    (
        "stream_c290_bf8",
        _avg((2, 10, 10, 290), (3, 3), (2, 2), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF8,
        _TILE,
        _DRAM,
        "flat",
    ),
    (
        "stream_bf4",
        _avg((1, 12, 12, 16), (3, 3), (1, 1), (0, 0, 0, 0), False, False),
        "avg_pool2d",
        _BF8,
        _TILE,
        _BF4,
        _TILE,
        _DRAM,
        "flat",
    ),
    (
        "avg_global_tile_n4",
        _avg((4, 7, 7, 64), (7, 7), (1, 1), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _TILE,
        _DRAM,
        "flat",
    ),
    ("global_008", global_geometry((6, 20, 50, 768)), "global_avg_pool2d", _BF16, _TILE, _BF16, _TILE, _DRAM, "nhwc"),
    ("global_rm_hwc", global_geometry((1, 230, 47, 4)), "global_avg_pool2d", _BF16, _RM, _BF16, _TILE, _L1, "hwc"),
    ("global_bf8_hwc", global_geometry((1, 8, 48, 9)), "global_avg_pool2d", _BF8, _TILE, _BF16, _TILE, _L1, "hwc"),
    (
        "global_bf8_out",
        global_geometry((2, 10, 44, 576)),
        "global_avg_pool2d",
        _BF16,
        _TILE,
        _BF8,
        _TILE,
        _DRAM,
        "nhwc",
    ),
    (
        "adaptive_uneven_bf8",
        adaptive_geometry((1, 17, 17, 64), (4, 3)),
        "adaptive_avg_pool2d",
        _BF8,
        _TILE,
        _BF16,
        _RM,
        _DRAM,
        "flat",
    ),
    (
        "adaptive_7x7_rm",
        adaptive_geometry((1, 14, 14, 480), (7, 7)),
        "adaptive_avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _DRAM,
        "flat",
    ),
]


@pytest.mark.parametrize("cid,inputs,entry,dtype,layout,out_dtype,out_layout,bt,form", CASES, ids=[c[0] for c in CASES])
def test_tile_out_and_entries(device, cid, inputs, entry, dtype, layout, out_dtype, out_layout, bt, form):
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
        extras={},
    )


def test_adaptive_refusal(device, expect_error):
    from ttnn.operations.gen_avg_pool2d import gen_adaptive_avg_pool2d

    x = ttnn.from_torch(torch.randn(1, 1, 40 * 40, 32), dtype=_BF16, layout=_RM, device=device)
    with expect_error(RuntimeError, "Adaptive pooling configuration not supported"):
        gen_adaptive_avg_pool2d(x, 1, 40, 40, 32, [14, 14])
