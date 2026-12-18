# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``minimum`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_minimum.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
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
                high=531.6399536132812,
                mean=194.5,
                std=227.8,
            ),
            T((1, 1, 2, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[512.0]),
        ),
        {},
        "ttnn.experimental.quasar binary op MINIMUM is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B",
        id="tt_postprocess_209",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_minimum(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "minimum" in HOST_OPS or all(f"minimum@{site}" in HOST_OPS for site in sites):
        pytest.skip("minimum or all its call sites are in RETINANET_HOST_OPS")
    check_call("minimum", device, args, kwargs, device_error)
