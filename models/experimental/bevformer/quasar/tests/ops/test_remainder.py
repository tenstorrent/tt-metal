# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``remainder`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_remainder.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:290 x2
    pytest.param(
        ["tt_nms_free_coder.py:290"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            10,
        ),
        {},
        "Expected integer scalar divisor (uint32 or int32)",
        id="tt_nms_free_coder_290",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_remainder(device, sites, args, kwargs, device_error):
    if "remainder" in HOST_OPS or any(f"remainder@{site}" in HOST_OPS for site in sites):
        pytest.skip("remainder or its call site is in BEVFORMER_HOST_OPS")
    check_call("remainder", device, args, kwargs, device_error)
