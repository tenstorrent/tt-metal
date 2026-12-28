# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``squeeze`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_squeeze.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_head.py:100 x2
    pytest.param(
        ["tt_head.py:100"],
        (
            T(
                (1, 1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=5.375,
                mean=1.617e-07,
                std=0.9999,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_100",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:157 x4
    pytest.param(
        ["tt_bevformer.py:157"],
        (
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            0,
        ),
        {},
        None,
        id="tt_bevformer_157",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_squeeze(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "squeeze" in HOST_OPS or all(f"squeeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("squeeze or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("squeeze", device, args, kwargs, device_error)
