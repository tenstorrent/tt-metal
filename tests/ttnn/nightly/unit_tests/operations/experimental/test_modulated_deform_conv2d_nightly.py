# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Nightly subset of the modulated_deform_conv2d unit tests.

Each test here delegates to the unit-test implementation so the assertions can never drift apart; only
the parameter sets are narrowed. The convolution cases keep one of each kind the kernel branches on:
corners pushed outside the input, a partial last block, several output-channel dest halves, a stride,
a non-square kernel, several channel passes per kernel position, and a BEVFormer backbone shape. The
waves test runs more blocks per core than L1 holds at once.
"""

import pytest

from tests.ttnn.unit_tests.operations.experimental.test_modulated_deform_conv2d import (
    test_modulated_deform_conv2d as _conv,
    test_modulated_deform_conv2d_cache_hit_fresh_buffers as _cache_hit_fresh_buffers,
    test_modulated_deform_conv2d_kernel_too_large as _kernel_too_large,
    test_modulated_deform_conv2d_l1_too_small as _l1_too_small,
    test_modulated_deform_conv2d_less_l1_misses_cache as _less_l1_misses_cache,
    test_modulated_deform_conv2d_matches_torchvision as _matches_torchvision,
    test_modulated_deform_conv2d_sharded_input as _sharded_input,
    test_modulated_deform_conv2d_waves as _waves,
    test_modulated_deform_conv2d_weight_multicast as _weight_multicast,
)


@pytest.mark.parametrize(
    "batch, in_h, in_w, channels, c_out, has_bias, relu, offset_scale, kernel_size, stride, padding, dilation",
    [
        (1, 8, 8, 32, 32, False, False, 2.0, (3, 3), (1, 1), (1, 1), (1, 1)),  # corners pushed outside
        (2, 5, 7, 64, 96, True, False, 1.0, (3, 3), (1, 1), (1, 1), (1, 1)),  # a partial last block
        (1, 16, 20, 64, 320, True, True, 2.0, (3, 3), (1, 1), (1, 1), (1, 1)),  # several dest halves
        (1, 19, 21, 64, 64, True, False, 1.0, (3, 3), (2, 2), (1, 1), (1, 1)),  # stride 2
        (1, 6, 10, 96, 64, True, False, 1.0, (1, 3), (1, 1), (0, 1), (1, 1)),  # non-square kernel
        (1, 12, 20, 512, 64, True, True, 4.0, (3, 3), (1, 1), (1, 1), (1, 1)),  # several channel passes
        (6, 29, 50, 512, 512, True, True, 4.0, (3, 3), (1, 1), (1, 1), (1, 1)),  # BEVFormer-base layer4
    ],
)
def test_modulated_deform_conv2d(
    device, batch, in_h, in_w, channels, c_out, has_bias, relu, offset_scale, kernel_size, stride, padding, dilation
):
    _conv(
        device, batch, in_h, in_w, channels, c_out, has_bias, relu, offset_scale, kernel_size, stride, padding, dilation
    )


def test_modulated_deform_conv2d_sharded_input(device):
    # 10 shards: most cores have no rows and only join the weight multicast.
    _sharded_input(device, 1, 16, 20, 64, 64, 32)


def test_modulated_deform_conv2d_waves(device):
    _waves(device)


def test_modulated_deform_conv2d_weight_multicast(device):
    _weight_multicast(device)


def test_modulated_deform_conv2d_matches_torchvision(device):
    _matches_torchvision(device)


@pytest.mark.parametrize("sharded", [False, True])
def test_modulated_deform_conv2d_cache_hit_fresh_buffers(device, sharded):
    _cache_hit_fresh_buffers(device, sharded)


def test_modulated_deform_conv2d_less_l1_misses_cache(device):
    _less_l1_misses_cache(device)


def test_modulated_deform_conv2d_l1_too_small(device, expect_error):
    _l1_too_small(device, expect_error)


def test_modulated_deform_conv2d_kernel_too_large(device, expect_error):
    _kernel_too_large(device, expect_error)
