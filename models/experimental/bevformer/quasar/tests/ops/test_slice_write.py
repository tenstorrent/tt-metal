# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice_write`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_slice_write.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:613 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:613"],
        (
            T((1, 6, 1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            T(
                (1, 6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=7.75,
                mean=0.04164,
                std=1.355,
            ),
            [0, 0, 10015, 0],
            [1, 6, 10016, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_spatial_cross_attention_613",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice_write(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "slice_write" in HOST_OPS or all(f"slice_write@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice_write or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("slice_write", device, args, kwargs, device_error)
