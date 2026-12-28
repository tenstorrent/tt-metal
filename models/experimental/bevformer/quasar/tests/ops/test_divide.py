# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``divide`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_divide.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:645 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:645"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-14.4375,
                high=13.375,
                mean=0.05723,
                std=1.693,
            ),
            T((1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0, 2.0]),
        ),
        {"dtype": ttnn.DataType.BFLOAT16, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_spatial_cross_attention_645",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_divide(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "divide" in HOST_OPS or all(f"divide@{site}" in HOST_OPS for site in sites):
        pytest.skip("divide or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("divide", device, args, kwargs, device_error)
