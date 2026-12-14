# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``le`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_le.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:320 x4
    pytest.param(
        ["tt_nms_free_coder.py:320"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.32181930541992,
                mean=5.13,
                std=25.27,
            ),
            61.2,
        ),
        {},
        None,
        id="tt_nms_free_coder_320",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:320 x2
    pytest.param(
        ["tt_nms_free_coder.py:320"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-4.705520153045654,
                high=2.8585433959960938,
                mean=-0.8911,
                std=2.011,
            ),
            10.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_320_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_le(device, sites, args, kwargs, device_error):
    if "le" in HOST_OPS or any(f"le@{site}" in HOST_OPS for site in sites):
        pytest.skip("le or its call site is in BEVFORMER_HOST_OPS")
    check_call("le", device, args, kwargs, device_error)
