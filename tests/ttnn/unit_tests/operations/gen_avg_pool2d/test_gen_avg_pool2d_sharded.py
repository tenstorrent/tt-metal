# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 — HEIGHT- and BLOCK-sharded L1 input (own shard zero-copy, cross-core halo).
Refinement 4 — WIDTH-sharded L1 input (channel slice per core, pooling core-local): RM sub-tile shards (8-channel
channel blocks), RM shard + TILE output (unpinned fallback), TILE R1 with straddling images, and R2 (global) on
TILE and RM width shards (c_blk-major units).

Covers the sharded paths the golden slice (018 / 019 / global_N1_H1_W49_C2048) does not reach:
HEIGHT on TILE input, RM BLOCK shards narrower than a channel tile (a stick slice spans several pages),
BLOCK with a 2-tile pinned channel block, and R2 (global) on HEIGHT RM and BLOCK TILE.
Gated with the golden suite's own runner; the shard spec comes from eval.sharding.auto_shard_config.
"""

import pytest
import ttnn
import torch

from eval.golden_tests.gen_avg_pool2d.helpers import run_gen_avg_pool2d
from eval.golden_tests.gen_avg_pool2d.axes import global_geometry

_BF16, _BF8, _BF4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_HS, _BS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED
_WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED


def _avg(shape, k, s, pad, ceil_mode=False, cip=True, div=None):
    return (shape, k, s, pad, ceil_mode, cip, div)


CASES = [
    # (id, inputs, entry, dtype, layout, out_dtype, out_layout, memory_layout, form)
    (
        "height_rm_rmout",
        _avg((2, 20, 24, 64), (3, 3), (1, 1), (1, 1, 1, 1)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _HS,
        "flat",
    ),
    (
        "height_tile_in",
        _avg((1, 30, 40, 96), (3, 3), (2, 2), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _RM,
        _HS,
        "flat",
    ),
    (
        "height_rm_tileout_ceil",
        _avg((1, 33, 33, 64), (3, 3), (2, 2), (1, 1, 1, 1), True, False),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF8,
        _TILE,
        _HS,
        "flat",
    ),
    (
        "block_rm_narrow_c40",
        _avg((1, 16, 16, 40), (2, 2), (2, 2), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _BS,
        "flat",
    ),
    (
        "block_rm_c256",
        _avg((2, 12, 12, 256), (3, 3), (2, 2), (1, 1, 1, 1)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _BS,
        "flat",
    ),
    (
        "block_tile_pin2",
        _avg((1, 28, 28, 512), (3, 3), (1, 1), (1, 1, 1, 1)),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _TILE,
        _BS,
        "flat",
    ),
    (
        "width_rm_subtile",
        _avg((1, 20, 20, 64), (5, 5), (4, 4), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _WS,
        "flat",
    ),
    (
        "width_rm_pad_ceil",
        _avg((2, 15, 17, 96), (3, 3), (2, 2), (1, 1, 1, 1), True, False),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _RM,
        _WS,
        "flat",
    ),
    (
        "width_rm_tileout",
        _avg((1, 16, 16, 64), (2, 2), (2, 2), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF16,
        _RM,
        _BF16,
        _TILE,
        _WS,
        "flat",
    ),
    (
        "width_tile_head",
        _avg((4, 7, 7, 256), (7, 7), (1, 1), (0, 0, 0, 0)),
        "avg_pool2d",
        _BF8,
        _TILE,
        _BF8,
        _TILE,
        _WS,
        "flat",
    ),
    (
        "width_tile_window",
        _avg((2, 14, 14, 128), (3, 3), (2, 2), (1, 1, 1, 1)),
        "avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _RM,
        _WS,
        "flat",
    ),
    ("global_width_tile", global_geometry((3, 7, 7, 256)), "global_avg_pool2d", _BF8, _TILE, _BF16, _TILE, _WS, "nhwc"),
    ("global_width_rm", global_geometry((2, 8, 8, 128)), "global_avg_pool2d", _BF16, _RM, _BF16, _TILE, _WS, "nhwc"),
    ("global_height_rm", global_geometry((2, 8, 8, 96)), "global_avg_pool2d", _BF16, _RM, _BF16, _TILE, _HS, "nhwc"),
    (
        "global_block_tile",
        global_geometry((2, 7, 7, 256)),
        "global_avg_pool2d",
        _BF16,
        _TILE,
        _BF16,
        _TILE,
        _BS,
        "nhwc",
    ),
]


@pytest.mark.parametrize(
    "cid, inputs, entry, dtype, layout, out_dtype, out_layout, ml, form", CASES, ids=[c[0] for c in CASES]
)
def test_sharded_input(device, cid, inputs, entry, dtype, layout, out_dtype, out_layout, ml, form):
    torch.manual_seed(0)
    run_gen_avg_pool2d(
        inputs,
        device=device,
        entry=entry,
        dtype=dtype,
        layout=layout,
        output_dtype=out_dtype,
        output_layout=out_layout,
        memory_layout=ml,
        buffer_type=ttnn.BufferType.L1,
        input_form=form,
        extras={},
    )
