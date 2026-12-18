# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``max_pool2d`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_max_pool2d.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_stem.py:65 x2
    pytest.param(
        ["tt_stem.py:65"],
        (),
        {
            "input_tensor": T(
                (1, 256, 256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=5.851,
                std=8.452,
            ),
            "batch_size": 1,
            "input_h": 256,
            "input_w": 256,
            "channels": 64,
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "dilation": [1, 1],
            "reallocate_halo_output": True,
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "config_tensor_in_dram": True,
        },
        None,
        id="tt_stem_65",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_max_pool2d(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "max_pool2d" in HOST_OPS or all(f"max_pool2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("max_pool2d or all its call sites are in RETINANET_HOST_OPS")
    check_call("max_pool2d", device, args, kwargs, device_error)
