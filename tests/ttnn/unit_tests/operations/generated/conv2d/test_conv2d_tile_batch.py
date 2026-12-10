# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A tile-layout input (regime UNBAND) and several images.

A TILE input, wherever it is (height-sharded in L1, interleaved in L1 or DRAM, from the host), flattened or as
[N, H, W, C] (whose tiles pad W: image row r starts at stick r * ceil32(W)), is staged per cluster as whole tiles,
untilized by the NEOs into a row-major band and gathered from it. Several images: no window reaches from one image
into the next. Plans pinned to several M groups so that neighbouring bands overlap by their halo and a band starts
inside an image. Both accumulators."""

import pytest

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    assert_close,
    call_arguments,
    compute_config,
    put,
    random_values,
    torch_conv2d,
)
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (n, h, w, c_in, c_out, kernel, stride, padding, layout, where the input is, nhwc, pinned plan or None)
CASES = {
    "tile_height_3x3_s1": (1, 8, 8, 32, 32, (3, 3), (1, 1), (1, 1), TILE, "L1/height", False, None),
    "tile_height_63_positions": (1, 7, 9, 64, 32, (3, 3), (1, 1), (1, 1), TILE, "L1/height", False, None),
    "tile_dram_nhwc_w_padded": (1, 7, 9, 64, 32, (3, 3), (1, 1), (1, 1), TILE, "DRAM", True, None),
    "tile_l1_1x1_s2": (1, 15, 14, 64, 128, (1, 1), (2, 2), (0, 0), TILE, "L1", False, None),
    "tile_host_nhwc_dense48": (1, 9, 9, 48, 32, (3, 3), (1, 1), (1, 1), TILE, "host", True, None),
    "tile_height_nhwc_20x20": (1, 20, 20, 64, 64, (3, 3), (1, 1), (1, 1), TILE, "L1/height", True, None),
    # 20 x 9 output positions: 6 tile-rows, 2 rounds, one an M group
    "tile_dram_3x3_s2_2_groups": (
        *(1, 40, 18, 32, 64, (3, 3), (2, 2), (1, 1), TILE, "DRAM", True),
        {"g_m": 2, "rounds_per_group": 1},
    ),
    "tile_1x1_s1_matmul": (1, 8, 8, 64, 64, (1, 1), (1, 1), (0, 0), TILE, "L1/height", False, None),
    "batch2_rm_height_3x3": (2, 8, 8, 32, 32, (3, 3), (1, 1), (1, 1), RM, "L1/height", False, None),
    "batch4_tile_height_1x1_s2": (4, 5, 6, 64, 32, (1, 1), (2, 2), (0, 0), TILE, "L1/height", False, None),
    # 300 positions: 10 tile-rows, 3 rounds, one an M group (bands start inside an image)
    "batch3_rm_dram_3x3_groups": (
        *(3, 10, 10, 32, 64, (3, 3), (1, 1), (1, 1), RM, "DRAM", True),
        {"g_m": 3, "rounds_per_group": 1},
    ),
    "batch3_tile_nhwc_l1_3x3_groups": (
        *(3, 10, 10, 32, 64, (3, 3), (1, 1), (1, 1), TILE, "L1", True),
        {"g_m": 3, "rounds_per_group": 1},
    ),
    "batch2_rm_height_3x3_s2": (2, 16, 16, 64, 64, (3, 3), (2, 2), (1, 1), RM, "L1/height", False, None),
}


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
@pytest.mark.parametrize("case", list(CASES))
def test_tile_and_batch(device, case, fp32_dest_acc_en):
    n, h, w, c_in, c_out, kernel, stride, padding, layout, where, nhwc, pinned = CASES[case]
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel, nhwc=nhwc)
    arguments = call_arguments(
        device,
        put(x, where, device, layout),
        wt,
        b,
        n,
        h,
        w,
        stride,
        padding,
        compute_config=compute_config(fp32_dest_acc_en),
    )
    plan = planning.plan_of(**arguments)
    assert plan.geo.unband == (layout == TILE), plan.geo
    if pinned:
        fields = dict(
            geo=plan.geo,
            threads=plan.threads,
            g_m=plan.g_m,
            g_n=plan.g_n,
            rounds_per_group=plan.rounds_per_group,
            m_b=plan.m_b,
            out_dram=plan.out_dram,
        )
        fields.update(pinned)
        plan = artifacts.Plan(**fields)
        assert (plan.g_m - 1) * plan.rounds_per_group < plan.num_rounds <= plan.g_m * plan.rounds_per_group
    out, dims, _ = _run(arguments, plan=plan)
    expected = torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding)
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.layout == TILE
    assert_close(ttnn.to_torch(out), expected, fp32_dest_acc_en)
