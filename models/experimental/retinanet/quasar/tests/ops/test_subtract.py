# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``subtract`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_subtract.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:190 x10
    pytest.param(
        ["tt_postprocess.py:190"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=3354352,
                unique=True,
            ),
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=3354351,
                unique=False,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op SUB is not supported for a DataType::INT32 Layout::TILE, b DataType::INT32 Layout::TILE, broadcast NONE",
        id="tt_postprocess_190",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:203 x10
    pytest.param(
        ["tt_postprocess.py:203"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-72.8125,
                high=546.0,
                mean=239.1,
                std=215.7,
            ),
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.6225814819335938,
                high=562.39501953125,
                mean=44.61,
                std=51.95,
            ),
        ),
        {},
        None,
        id="tt_postprocess_203",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_subtract(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "subtract" in HOST_OPS or all(f"subtract@{site}" in HOST_OPS for site in sites):
        pytest.skip("subtract or all its call sites are in RETINANET_HOST_OPS")
    check_call("subtract", device, args, kwargs, device_error)
