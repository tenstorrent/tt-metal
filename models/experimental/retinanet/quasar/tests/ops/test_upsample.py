# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``upsample`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_upsample.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:420 x2
    pytest.param(
        ["utils.py:420"],
        (
            T(
                (1, 16, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
        ),
        {
            "scale_factor": 2,
            "mode": "nearest",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="utils_420",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:420 x2
    pytest.param(
        ["utils.py:420"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=8.875,
                mean=-0.04143,
                std=2.503,
            ),
        ),
        {
            "scale_factor": 2,
            "mode": "nearest",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="utils_420_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_upsample(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "upsample" in HOST_OPS or all(f"upsample@{site}" in HOST_OPS for site in sites):
        pytest.skip("upsample or all its call sites are in RETINANET_HOST_OPS")
    check_call("upsample", device, args, kwargs, device_error)
