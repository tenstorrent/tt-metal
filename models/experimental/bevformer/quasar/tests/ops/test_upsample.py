# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``upsample`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_upsample.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:189 x12
    pytest.param(
        ["tt_fpn.py:189"],
        (
            T(
                (1, 29, 50, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            2,
        ),
        {},
        None,
        id="tt_fpn_189",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:189 x12
    pytest.param(
        ["tt_fpn.py:189"],
        (
            T(
                (1, 58, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05644,
                std=1.237,
            ),
            2,
        ),
        {},
        None,
        id="tt_fpn_189_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_upsample(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "upsample" in HOST_OPS or all(f"upsample@{site}" in HOST_OPS for site in sites):
        pytest.skip("upsample or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("upsample", device, args, kwargs, device_error)
