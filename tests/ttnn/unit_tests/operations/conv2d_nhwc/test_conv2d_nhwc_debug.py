# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""conv2d_nhwc debug tests — DO NOT DELETE (documents the debugging process).

Wide-N / wide-image / large-block geometries the acceptance test does not reach
(block_n_tiles >= 4, out_subblock_w = 4, multi-segment bank-run window fills).
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.conv2d_nhwc.test_conv2d_nhwc import _run_case

DEBUG_GEOMETRIES = [
    ("wide_n_3x3", (1, 16, 32, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, False),
    ("wide_n256_3x3", (1, 32, 64, 128), 256, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, False),
    ("wide_img_3x3", (1, 66, 256, 64), 128, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("wide_n_1x1", (1, 32, 256, 256), 128, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, False),
    ("mid_3x3", (1, 130, 256, 128), 256, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("c003_h66", (1, 66, 1024, 64), 128, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("c003_h130", (1, 130, 1024, 64), 128, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("c003_h258", (1, 258, 1024, 64), 128, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("c003_full", (1, 514, 1024, 64), 128, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
]


@pytest.mark.parametrize("geometry", DEBUG_GEOMETRIES, ids=[g[0] for g in DEBUG_GEOMETRIES])
def test_conv2d_nhwc_debug(device, geometry):
    _run_case(device, geometry[1:], ttnn.bfloat16, True, ttnn.MathFidelity.HiFi4)


# Mixed-precision cells that SUPPORTED claims (dtype != weight_dtype / output_dtype).
MIXED = [
    ("bf16_act_fp32_w", ttnn.bfloat16, ttnn.float32, ttnn.bfloat16),
    ("bf16_act_fp32_out", ttnn.bfloat16, ttnn.bfloat16, ttnn.float32),
    ("fp32_act_bf16_w_bf16_out", ttnn.float32, ttnn.bfloat16, ttnn.bfloat16),
]


@pytest.mark.parametrize("mixed", MIXED, ids=[m[0] for m in MIXED])
@pytest.mark.parametrize("geom_id", ["non_square_unaligned", "grouped", "large_cin_k_chunked"])
def test_conv2d_nhwc_mixed_dtypes(device, mixed, geom_id):
    from tests.ttnn.unit_tests.operations.conv2d_nhwc.test_conv2d_nhwc import GEOMETRIES

    geometry = next(g for g in GEOMETRIES if g[0] == geom_id)
    _, dtype, wdtype, odtype = mixed
    _run_case(device, geometry[1:], dtype, True, ttnn.MathFidelity.HiFi4, weight_dtype=wdtype, output_dtype=odtype)
