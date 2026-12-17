# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``atan2`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_atan2.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:86 x2
    pytest.param(
        ["tt_nms_free_coder.py:86"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.41015625,
                high=-0.048095703125,
                mean=-0.1769,
                std=0.05807,
            ),
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1787109375,
                high=0.1103515625,
                mean=-0.02532,
                std=0.05868,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_86",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_atan2(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "atan2" in HOST_OPS or all(f"atan2@{site}" in HOST_OPS for site in sites):
        pytest.skip("atan2 or all its call sites are in VAD_HOST_OPS")
    check_call("atan2", device, args, kwargs, device_error)
