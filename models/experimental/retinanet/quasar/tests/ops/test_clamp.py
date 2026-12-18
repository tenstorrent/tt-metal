# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``clamp`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_clamp.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:201 x10
    pytest.param(
        ["tt_postprocess.py:201"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.609375,
                high=3.609375,
                mean=0.3434,
                std=0.9591,
            ),
        ),
        {"max": 4.135166556742356},
        None,
        id="tt_postprocess_201",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:209 x20
    pytest.param(
        ["tt_postprocess.py:209"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-513.1818237304688,
                high=512.0,
                mean=194.5,
                std=227.7,
            ),
        ),
        {"min": 0.0},
        None,
        id="tt_postprocess_209",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_clamp(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "clamp" in HOST_OPS or all(f"clamp@{site}" in HOST_OPS for site in sites):
        pytest.skip("clamp or all its call sites are in RETINANET_HOST_OPS")
    check_call("clamp", device, args, kwargs, device_error)
