# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``max_pool2d`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_max_pool2d.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1174 x12
    pytest.param(
        ["tt_resnet.py:1174"],
        (),
        {
            "input_tensor": T(
                (1, 1, 371200, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.1338,
                std=0.2113,
            ),
            "batch_size": 1,
            "input_h": 464,
            "input_w": 800,
            "channels": 64,
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "dilation": [1, 1],
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "ceil_mode": False,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "output_layout": ttnn.Layout.TILE,
            "config_tensor_in_dram": True,
        },
        None,
        id="tt_resnet_1174",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_max_pool2d(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "max_pool2d" in HOST_OPS or all(f"max_pool2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("max_pool2d or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("max_pool2d", device, args, kwargs, device_error)
