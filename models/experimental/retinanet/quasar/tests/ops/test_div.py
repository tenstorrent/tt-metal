# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``div`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_div.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:189 x10
    pytest.param(
        ["tt_postprocess.py:189"],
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
            91,
        ),
        {"rounding_mode": "floor"},
        "ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_postprocess_189",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_div(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "div" in HOST_OPS or all(f"div@{site}" in HOST_OPS for site in sites):
        pytest.skip("div or all its call sites are in RETINANET_HOST_OPS")
    check_call("div", device, args, kwargs, device_error)
