# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``remainder`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_remainder.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:28 x2
    pytest.param(
        ["tt_nms_free_coder.py:28"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=20,
                high=2900,
                unique=True,
            ),
            10,
        ),
        {},
        "Expected integer scalar divisor (uint32 or int32)",
        id="tt_nms_free_coder_28",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:28 x2
    pytest.param(
        ["tt_nms_free_coder.py:28"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=299,
                unique=True,
            ),
            3,
        ),
        {},
        "Expected integer scalar divisor (uint32 or int32)",
        id="tt_nms_free_coder_28_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_remainder(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "remainder" in HOST_OPS or all(f"remainder@{site}" in HOST_OPS for site in sites):
        pytest.skip("remainder or all its call sites are in VAD_HOST_OPS")
    check_call("remainder", device, args, kwargs, device_error)
