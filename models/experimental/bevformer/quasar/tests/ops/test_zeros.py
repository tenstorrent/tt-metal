# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``zeros`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_zeros.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import DEVICE, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x2
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                92800,
                64,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x2
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                23200,
                128,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x3
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                5800,
                256,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x2
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                1450,
                512,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x1
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                1484800,
                8,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.TILE,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x1
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                23200,
                256,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:565 x2
    pytest.param(
        ["tt_common.py:565"],
        (
            (
                1,
                1,
                1450,
                256,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "layout": ttnn.Layout.ROW_MAJOR,
            "device": DEVICE,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_565_7",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_zeros(device, sites, args, kwargs, device_error):
    if "zeros" in HOST_OPS or any(f"zeros@{site}" in HOST_OPS for site in sites):
        pytest.skip("zeros or its call site is in BEVFORMER_HOST_OPS")
    check_call("zeros", device, args, kwargs, device_error)
