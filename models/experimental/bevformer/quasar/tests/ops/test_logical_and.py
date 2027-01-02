# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``logical_and`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_logical_and.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:234 x2, models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:236 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:234", "tt_point_sampling_3d_2d.py:236"],
        (
            T((1, 6, 1250, 256), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((1, 6, 1250, 256), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_234",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:359 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:359"],
        (
            T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_359",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:316 x6, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:320 x4
    pytest.param(
        ["tt_nms_free_coder.py:316", "tt_nms_free_coder.py:320"],
        (
            T((1, 300, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[1.0]),
            T((1, 300, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[1.0]),
        ),
        {},
        None,
        id="tt_nms_free_coder_316",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_logical_and(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "logical_and" in HOST_OPS or all(f"logical_and@{site}" in HOST_OPS for site in sites):
        pytest.skip("logical_and or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("logical_and", device, args, kwargs, device_error)
