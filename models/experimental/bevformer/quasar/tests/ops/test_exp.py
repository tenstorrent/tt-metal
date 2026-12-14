# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``exp`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_exp.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:307 x2
    pytest.param(
        ["tt_nms_free_coder.py:307"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=0.04336,
                std=6.652,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_307",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_exp(device, sites, args, kwargs, device_error):
    if "exp" in HOST_OPS or any(f"exp@{site}" in HOST_OPS for site in sites):
        pytest.skip("exp or its call site is in BEVFORMER_HOST_OPS")
    check_call("exp", device, args, kwargs, device_error)
