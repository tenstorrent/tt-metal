# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``multiply`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_multiply.py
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
                high=36861,
                unique=False,
            ),
            91,
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_postprocess_190",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:200 x10, models/experimental/retinanet/quasar/tt/tt_postprocess.py:201 x10
    pytest.param(
        ["tt_postprocess.py:200", "tt_postprocess.py:201"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8203125,
                high=1.5,
                mean=-0.1163,
                std=0.5428,
            ),
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=22.0,
                high=70.0,
                mean=41.86,
                std=12.87,
                integral=True,
            ),
        ),
        {},
        None,
        id="tt_postprocess_200",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:202 x10
    pytest.param(
        ["tt_postprocess.py:202"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2451629638671875,
                high=1124.7900390625,
                mean=89.22,
                std=103.9,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_postprocess_202",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_multiply(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "multiply" in HOST_OPS or all(f"multiply@{site}" in HOST_OPS for site in sites):
        pytest.skip("multiply or all its call sites are in RETINANET_HOST_OPS")
    check_call("multiply", device, args, kwargs, device_error)
