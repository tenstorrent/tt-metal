# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``softmax`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_softmax.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:367 x1
    pytest.param(
        ["decoder.py:367"],
        (
            T(
                (1, 300, 8, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.75,
                high=4.25,
                mean=0.3845,
                std=1.151,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="decoder_367",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_softmax(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "softmax" in HOST_OPS or all(f"softmax@{site}" in HOST_OPS for site in sites):
        pytest.skip("softmax or all its call sites are in RTDETR_HOST_OPS")
    check_call("softmax", device, args, kwargs, device_error)
