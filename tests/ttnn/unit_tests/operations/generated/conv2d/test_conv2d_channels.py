# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Channel counts that are not multiples of 32.

Input channels that are not (regime DENSE): a tile-row's window is one dense im2col block, the taps back to back and
the K tail zeroed. Output channels that are not: the last output tile carries padding columns that never reach the
logical shape. Every placement the op takes (height-sharded in L1 on shards that cut image rows, interleaved in L1 or
DRAM, from the host), strides 1 and 2, windows reaching into the padding, and both accumulators."""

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
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.conv2d import conv2d

# (n, h, w, c_in, c_out, kernel, stride, padding, where the input is: "L1/<shards>", "L1", "DRAM", "host")
CASES = {
    "in48_3x3_s1_l1_5_shards": (1, 9, 9, 48, 32, (3, 3), (1, 1), (1, 1), "L1/5"),
    "in48_3x3_s1_dram": (1, 9, 9, 48, 32, (3, 3), (1, 1), (1, 1), "DRAM"),
    "in16_3x3_s2_host": (1, 15, 13, 16, 64, (3, 3), (2, 2), (1, 1), "host"),
    "in24_3x3_s1_l1_interleaved_out40": (1, 10, 12, 24, 40, (3, 3), (1, 1), (1, 1), "L1"),
    "in16_1x1_out1_host": (1, 4, 84, 16, 1, (1, 1), (1, 1), (0, 0), "host"),
    "out80_1x1_l1_3_shards": (1, 20, 20, 128, 80, (1, 1), (1, 1), (0, 0), "L1/3"),
    "out80_1x1_host": (1, 20, 20, 128, 80, (1, 1), (1, 1), (0, 0), "host"),
    "in48_1x1_s2_out72_dram": (1, 15, 14, 48, 72, (1, 1), (2, 2), (0, 0), "DRAM"),
}


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
@pytest.mark.parametrize("case", list(CASES))
def test_channels(device, case, fp32_dest_acc_en):
    n, h, w, c_in, c_out, kernel, stride, padding, where = CASES[case]
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel)
    arguments = call_arguments(
        device, put(x, where, device), wt, b, n, h, w, stride, padding, compute_config=compute_config(fp32_dest_acc_en)
    )
    out, dims, (weight, bias) = conv2d(**arguments)
    expected = torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding)
    assert tuple(out.shape) == tuple(expected.shape) == (1, 1, expected.shape[2], c_out)
    assert int(weight.shape[-1]) >= c_out and int(bias.shape[-1]) >= c_out
    if where.startswith("L1"):
        assert memory_axes(out) == {"memory_config": "L1", "sharding": "height"}, memory_axes(out)
    assert_close(ttnn.to_torch(out), expected, fp32_dest_acc_en)
