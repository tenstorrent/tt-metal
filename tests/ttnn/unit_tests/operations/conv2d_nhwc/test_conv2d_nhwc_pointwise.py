# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: bank-run pointwise gather / write + resident weights.

Pins that the bank-major row permutation (conv2d_nhwc_common.hpp bank_group) is exact on the shapes
where it is easy to get wrong: groups of unequal size (valid_px not a multiple of the DRAM bank
count), blocks spanning several image rows (block_w_out == W_out), a ragged last w-block, the bias
K-block (two K-blocks -> resident weights over two slots) and fp32 pages. Each case also asserts the
bank-run path was actually selected.
"""

import pytest
import ttnn

import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd
from tests.ttnn.unit_tests.operations.conv2d_nhwc.test_conv2d_nhwc import _run_case

# (id, input_shape, C_out, kernel, stride, padding, dilation, groups, with_bias)
POINTWISE = [
    ("ragged_groups_bias", (1, 7, 37, 64), 32, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, True),
    ("multi_image_rows", (2, 9, 24, 96), 64, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, False),
    ("multi_row_coalesced", (1, 9, 8, 32), 32, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, True),
    ("wide_ragged_w_block", (1, 3, 700, 128), 128, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, True),
]

PRECISIONS = [
    ("bf16_fp32acc_hifi4", ttnn.bfloat16, True, ttnn.MathFidelity.HiFi4),
    ("fp32_fp32acc_hifi4", ttnn.float32, True, ttnn.MathFidelity.HiFi4),
]


@pytest.mark.parametrize("precision", PRECISIONS, ids=[p[0] for p in PRECISIONS])
@pytest.mark.parametrize("geometry", POINTWISE, ids=[g[0] for g in POINTWISE])
def test_conv2d_nhwc_bank_run(device, geometry, precision, monkeypatch):
    seen = []
    real = pd._bank_run_applies

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(pd, "_bank_run_applies", spy)
    _, dtype, fp32_dest, fidelity = precision
    _run_case(device, geometry[1:], dtype, fp32_dest, fidelity)
    assert seen == [True], "bank-run pointwise path was not selected"
