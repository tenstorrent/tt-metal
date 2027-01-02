# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``atan2`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_atan2.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:306 x2
    pytest.param(
        ["tt_nms_free_coder.py:306"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.03398,
                std=6.679,
            ),
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.33203125,
                high=1.7275390625,
                mean=0.002042,
                std=0.0901,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_306",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_atan2(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "atan2" in HOST_OPS or all(f"atan2@{site}" in HOST_OPS for site in sites):
        pytest.skip("atan2 or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("atan2", device, args, kwargs, device_error)
