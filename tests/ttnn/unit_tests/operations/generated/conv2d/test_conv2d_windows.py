# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Windows where the gather's run reader is easiest to get wrong.

1x1 with stride 1 and 3x3 with stride 2 on an input height-sharded on a shard height that is not a multiple of the
image width, so the stride-2 runs of a row (sticks stride_w apart, read from one precomposed NoC address per shard
piece) cross shard boundaries, on an odd image whose last column falls in the right padding. Larger square kernels
(4x4, 5x5, 7x7) with and without padding. Both accumulators."""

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
from ttnn.operations.generated.conv2d import conv2d

# (n, h, w, c_in, c_out, kernel, stride, padding, input shards)
CASES = {
    "s2_odd_7_shards": (1, 15, 13, 64, 32, (3, 3), (2, 2), (1, 1), 7),
    "s2_wide_c_5_shards": (1, 16, 18, 256, 64, (3, 3), (2, 2), (1, 1), 5),
    "1x1_s1_3_shards": (1, 14, 14, 256, 1024, (1, 1), (1, 1), (0, 0), 3),
    # K_t = 9 x 16 = 144 > 127: the K split over two window and two weight rings
    "s2_512_k_split_3_shards": (1, 10, 10, 512, 128, (3, 3), (2, 2), (1, 1), 3),
    # Larger square kernels, and no padding under a kernel. Two images each, so windows stop at an image's edge
    # inside a shard: a 7x7 with stride 2 on 3 channels (DENSE, 6-byte sticks), a 4x4 with stride 1 and no padding
    # on 16 channels (DENSE; the form of ResNet-50's folded stem), a 5x5 with stride 1 and no padding on whole tiles
    # (25 tap entries a tile-row), and a 7x7 with stride 2 and no padding on 64 channels (49 taps x 2 tiles:
    # K_t = 98 in one ring, WINDOW_DEPTH_BLOCKS 98).
    "stem_7x7_s2_c3_5_shards": (2, 30, 29, 3, 64, (7, 7), (2, 2), (3, 3), 5),
    "fold_4x4_s1_valid_c16_3_shards": (2, 21, 19, 16, 64, (4, 4), (1, 1), (0, 0), 3),
    "5x5_s1_valid_4_shards": (2, 13, 12, 32, 64, (5, 5), (1, 1), (0, 0), 4),
    "7x7_s2_valid_c64_3_shards": (1, 23, 21, 64, 32, (7, 7), (2, 2), (0, 0), 3),
}


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
@pytest.mark.parametrize("case", list(CASES))
def test_window(device, case, fp32_dest_acc_en):
    n, h, w, c_in, c_out, kernel, stride, padding, shards = CASES[case]
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel)
    arguments = call_arguments(
        device,
        put(x, f"L1/{shards}", device),
        wt,
        b,
        n,
        h,
        w,
        stride,
        padding,
        compute_config=compute_config(fp32_dest_acc_en),
    )
    out, dims, _ = conv2d(**arguments)
    expected = torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding)
    assert tuple(out.shape) == tuple(expected.shape)
    assert dims == (
        (h + 2 * padding[0] - kernel[0]) // stride[0] + 1,
        (w + 2 * padding[1] - kernel[1]) // stride[1] + 1,
    )
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert_close(ttnn.to_torch(out), expected, fp32_dest_acc_en)
