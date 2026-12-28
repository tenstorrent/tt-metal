# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``clamp`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_clamp.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:329 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:329"],
        (
            T(
                (6, 1, 40000, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6717440.0,
                high=4980736.0,
                mean=-618600.0,
                std=1407000.0,
            ),
            -10.0,
            10.0,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_329",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:370 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:370"],
        (
            T(
                (1, 1, 40000, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
        ),
        {"min": 1.0},
        None,
        id="tt_spatial_cross_attention_370",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_clamp(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "clamp" in HOST_OPS or all(f"clamp@{site}" in HOST_OPS for site in sites):
        pytest.skip("clamp or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("clamp", device, args, kwargs, device_error)
