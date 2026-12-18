# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``add_`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_add_.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:312 x4
    pytest.param(
        ["tt_bottleneck.py:312"],
        (
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.75,
                high=49.25,
                mean=-0.6625,
                std=3.98,
            ),
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-166.0,
                high=71.5,
                mean=-3.9,
                std=11.53,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]},
        None,
        id="tt_bottleneck_312",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:312 x4
    pytest.param(
        ["tt_bottleneck.py:312"],
        (
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-25.25,
                high=22.875,
                mean=-0.2128,
                std=2.622,
            ),
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-47.0,
                high=40.25,
                mean=-1.376,
                std=4.927,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]},
        None,
        id="tt_bottleneck_312_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:312 x4
    pytest.param(
        ["tt_bottleneck.py:312"],
        (
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-15.0625,
                high=23.75,
                mean=-0.7716,
                std=2.476,
            ),
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-20.0,
                high=14.1875,
                mean=-0.5771,
                std=1.953,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]},
        None,
        id="tt_bottleneck_312_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:312 x4
    pytest.param(
        ["tt_bottleneck.py:312"],
        (
            T(
                (1, 16, 16, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-34.25,
                high=22.625,
                mean=-5.449,
                std=4.871,
            ),
            T(
                (1, 16, 16, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-27.875,
                high=18.625,
                mean=-4.539,
                std=3.966,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]},
        None,
        id="tt_bottleneck_312_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_add_(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "add_" in HOST_OPS or all(f"add_@{site}" in HOST_OPS for site in sites):
        pytest.skip("add_ or all its call sites are in RETINANET_HOST_OPS")
    check_call("add_", device, args, kwargs, device_error)
