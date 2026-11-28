# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: element formats float32, int32, uint32, bfloat8_b, bfloat4_b.

Every value is moved in x's own storage format (no conversion): 32-bit formats are graded bit-exact,
block formats within one quantization step (the golden harness's own run_scenario and TOLERANCES).
Beyond the production cells: each format on every regime and placement it can take, including the
native block_rows regime (block-format row begins / heights inside a tile, the <= 2 input tiles an
output tile draws from, face rows moved with their shared-exponent bytes).
"""

import pytest
import ttnn

from eval.golden_tests.g6_slice.feature_spec import CASES, host_scenario
from eval.golden_tests.g6_slice.helpers import run_scenario
from ttnn.operations.g6_slice import describe_plan, g6_slice

from .test_g6_slice_placements import _device, _sharded

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT

# Production cells: one or two per (dtype, layout, placement, regime) class of the case list.
PRODUCTION = [912, 706, 839, 818, 585, 901, 904, 1973, 1974, 12, 13]


@pytest.mark.parametrize("case_id", PRODUCTION)
def test_production(device, case_id):
    run_scenario(CASES[case_id], device=device, op=g6_slice)


# (label, shape, starts, ends, regime) — rule cases per regime.
TILE_RULES = [
    ("page_copy", (2, 96, 128), (1, 32, 32), (2, 96, 128), "page_copy"),
    ("row_runs_begin", (1, 1, 128, 64), (0, 0, 17, 0), (1, 1, 82, 64), "row_runs"),
    ("row_runs_height", (2, 64, 64), (0, 0, 0), (2, 40, 64), "row_runs"),
    ("col_realign", (1, 1, 96, 128), (0, 0, 17, 20), (1, 1, 90, 120), "col_realign"),
    ("col_realign_16", (1, 64, 128), (0, 0, 16), (1, 64, 112), "col_realign"),
    ("narrow_last_col", (3, 64, 80), (0, 0, 0), (3, 64, 44), "page_copy"),
]
BLOCK_RULES = [
    ("page_copy", (2, 96, 128), (1, 32, 32), (2, 96, 128), "page_copy"),
    ("rows_two_tiles", (1, 1, 128, 64), (0, 0, 17, 0), (1, 1, 82, 64), "block_rows"),
    ("rows_height", (2, 64, 64), (0, 0, 0), (2, 40, 64), "block_rows"),
    ("rows_31", (4, 4096 // 32, 96), (0, 31, 0), (4, 128, 96), "block_rows"),
    ("rows_upper_only", (1, 96, 64), (0, 8, 0), (1, 30, 64), "block_rows"),
    ("rows_lead", (3, 2, 70, 64), (1, 0, 5, 32), (3, 2, 70, 64), "block_rows"),
]


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.uint32], ids=["fp32", "int32", "uint32"])
@pytest.mark.parametrize("rule", TILE_RULES, ids=[r[0] for r in TILE_RULES])
def test_32bit_tile(device, dtype, rule):
    label, shape, starts, ends, regime = rule
    s = host_scenario(label, shape, starts, ends, dtype=dtype)
    run_scenario(s, device=device, op=g6_slice)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
@pytest.mark.parametrize("memory", ["dram_interleaved", "l1_interleaved"])
@pytest.mark.parametrize("rule", BLOCK_RULES, ids=[r[0] for r in BLOCK_RULES])
def test_block_tile(device, dtype, memory, rule):
    label, shape, starts, ends, regime = rule
    s = host_scenario(label, shape, starts, ends, dtype=dtype, memory=memory)
    run_scenario(s, device=device, op=g6_slice)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.uint32], ids=["fp32", "int32", "uint32"])
@pytest.mark.parametrize(
    "shape,starts,ends",
    [
        ((16, 4096, 12), (9, 0, 0), (16, 4096, 12)),
        ((1, 8192), (0, 7811), (1, 7932)),
        ((5, 3, 17), (1, 1, 3), (4, 3, 16)),
    ],
    ids=["lead", "last_dim_unaligned", "rank3_mixed"],
)
def test_32bit_row_major(device, dtype, shape, starts, ends):
    s = host_scenario("rm", shape, starts, ends, dtype=dtype, layout=RM)
    run_scenario(s, device=device, op=g6_slice)


@pytest.mark.parametrize(
    "dtype", [ttnn.float32, ttnn.int32, ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["fp32", "int32", "bfp8", "bfp4"]
)
@pytest.mark.parametrize(
    "starts,ends", [((0, 0), (32, 2048)), ((0, 288), (32, 9056)), ((7, 512), (30, 2560))], ids=["whole", "cols", "rows"]
)
def test_width_sharded(device, dtype, starts, ends):
    s = _sharded("ws", (32, 9216), starts, ends)
    s["dtype"] = dtype
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and starts[1] % 32:
        pytest.skip("block format column shift is an EXCLUSIONS cell")
    run_scenario(s, device=device, op=g6_slice)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.bfloat8_b], ids=["fp32", "int32", "bfp8"])
def test_device_begin(device, dtype):
    s = _device("dev", (1, 256, 64), TILE, 1, 4, 64)
    s["dtype"] = dtype
    run_scenario(s, device=device, op=g6_slice)


def test_int32_device_begin_row_major(device):
    s = _device("dev_rm", (4, 64, 40), RM, 2, 1, 0)
    s["dtype"] = ttnn.int32
    run_scenario(s, device=device, op=g6_slice)


def test_block_w_non_aligned_excluded(device, expect_error):
    x = ttnn.from_torch(__import__("torch").randn(64, 64), dtype=ttnn.bfloat8_b, layout=TILE, device=device)
    with expect_error(NotImplementedError, "w_non_aligned"):
        g6_slice(x, [0, 16], [64, 64])


def test_block_rows_plan(device):
    import torch

    x = ttnn.from_torch(torch.randn(128, 64), dtype=ttnn.bfloat4_b, layout=TILE, device=device)
    assert describe_plan(x, [17, 0], [82, 64])["regime"] == "block_rows"
