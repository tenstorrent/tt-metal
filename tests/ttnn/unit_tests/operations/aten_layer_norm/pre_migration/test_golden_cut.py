# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_layer_norm: every value of every SUPPORTED axis in at least one case, plus the
smallest call and the model calls that do the most work per call.

SUPPORTED (ttnn/ttnn/operations/aten_layer_norm/aten_layer_norm.py):
    dtype {bfloat16, float32}, layout {TILE}, affine {weight_bias, weight, bias, none}, stats {False, True},
    norm_dims {last, last_two, beyond_two}, alignment {tile_aligned, w_non_aligned, h_non_aligned}; EXCLUSIONS empty.

The golden suite (eval/golden_tests/aten_layer_norm/) is not in this checkout, so the cut takes its shapes from the
op's own docstring and the models it serves (SDXL's transformer blocks, CLIP's 77 tokens) and checks every output
with ln_reference.py: torch.native_layer_norm in float64 on the CPU, eval.metrics.DEFAULT_TOLERANCES for x's dtype,
zeros in every output's tile padding, x's padding NaN.

Every call goes through the acceptance suite's ``aten_layer_norm_op`` fixture (the same source / native selection).
"""

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.ln_reference import run_and_check
from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.test_acceptance import (  # noqa: F401
    aten_layer_norm_op,
)

BF16, FP32 = ttnn.bfloat16, ttnn.float32

# (x shape, k, dtype, affine, stats); the axes each case covers in the comment (norm_dims / alignment / affine).
GOLDEN_CASES = [
    # largest: SDXL's 4096-token transformer layer norm, both CFG halves (5.2M elements)
    pytest.param((2, 4096, 640), 1, BF16, "weight_bias", False, id="sdxl_2x4096x640_bf16"),  # last / aligned / wb
    pytest.param((2, 1024, 1280), 1, FP32, "weight_bias", True, id="sdxl_2x1024x1280_fp32"),  # last / aligned / wb
    pytest.param((2, 77, 1280), 1, BF16, "weight", False, id="clip_2x77x1280_weight"),  # last / h_non_aligned / w
    pytest.param((4, 256, 1024), 1, BF16, "weight", True, id="rows_4x256x1024_weight"),  # last / aligned / w
    pytest.param((5, 64, 1000), 1, FP32, "none", False, id="w_pad_5x64x1000_fp32"),  # last / w_non_aligned / none
    pytest.param((1, 32, 8192), 1, FP32, "weight_bias", False, id="wide_1x32x8192_fp32"),  # last / aligned / wb
    pytest.param((1, 77, 768), 2, FP32, "bias", True, id="k2_77x768_fp32_bias"),  # last_two / h_non_aligned / b
    pytest.param((8, 64, 64), 2, BF16, "weight_bias", False, id="k2_8x64x64_bf16"),  # last_two / aligned / wb
    pytest.param((2, 4, 30, 100), 3, BF16, "none", True, id="k3_2x4x30x100_bf16"),  # beyond_two / w_non_aligned
    pytest.param((3, 2, 64, 64), 3, FP32, "weight", False, id="k3_3x2x64x64_fp32"),  # beyond_two / aligned / w
    # smallest: one element (variance 0: out = bias, rstd = 1 / sqrt(eps))
    pytest.param((1,), 1, BF16, "weight_bias", True, id="smallest_1_element"),  # last / w_non_aligned / wb
]


@pytest.mark.parametrize(("shape", "k", "dtype", "affine", "stats"), GOLDEN_CASES)
def test_golden_cut(aten_layer_norm_op, device, shape, k, dtype, affine, stats):
    run_and_check(aten_layer_norm_op, device, shape, k, dtype, affine, stats=stats, seed=sum(shape))
