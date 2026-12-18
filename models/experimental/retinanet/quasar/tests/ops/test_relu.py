# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``relu`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_relu.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_fpn.py:218 x2, models/experimental/retinanet/quasar/tt/utils.py:573 x4
    pytest.param(
        ["tt_fpn.py:218", "utils.py:573"],
        (
            T(
                (1, 8, 8, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.625,
                high=19.375,
                mean=-4.728,
                std=7.128,
            ),
        ),
        {},
        None,
        id="tt_fpn_218",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:573 x4
    pytest.param(
        ["utils.py:573"],
        (
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.65625,
                high=5.0,
                mean=-0.2364,
                std=0.9835,
            ),
        ),
        {},
        None,
        id="utils_573",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:573 x4
    pytest.param(
        ["utils.py:573"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0625,
                high=4.75,
                mean=-0.2365,
                std=0.9816,
            ),
        ),
        {},
        None,
        id="utils_573_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:573 x4
    pytest.param(
        ["utils.py:573"],
        (
            T(
                (1, 16, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=3.125,
                mean=-0.2332,
                std=0.984,
            ),
        ),
        {},
        None,
        id="utils_573_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:573 x4
    pytest.param(
        ["utils.py:573"],
        (
            T(
                (1, 4, 4, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.90625,
                high=3.71875,
                mean=-0.2271,
                std=0.9831,
            ),
        ),
        {},
        None,
        id="utils_573_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_relu(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "relu" in HOST_OPS or all(f"relu@{site}" in HOST_OPS for site in sites):
        pytest.skip("relu or all its call sites are in RETINANET_HOST_OPS")
    check_call("relu", device, args, kwargs, device_error)
