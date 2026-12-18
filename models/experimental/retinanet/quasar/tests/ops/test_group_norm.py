# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``group_norm`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_group_norm.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:555 x4
    pytest.param(
        ["utils.py:555"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-118.0,
                high=114.5,
                mean=-8.727,
                std=29.17,
            ),
        ),
        {
            "num_groups": 32,
            "epsilon": 1e-05,
            "input_mask": None,
            "weight": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7578125,
                high=1.1953125,
                mean=0.9754,
                std=0.07322,
            ),
            "bias": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.671875,
                high=-0.0263671875,
                mean=-0.2219,
                std=0.07863,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "inplace": False,
            "num_out_blocks": -1,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_555",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:555 x4
    pytest.param(
        ["utils.py:555"],
        (
            T(
                (1, 1, 1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-114.0,
                high=73.0,
                mean=-9.858,
                std=23.93,
            ),
        ),
        {
            "num_groups": 32,
            "epsilon": 1e-05,
            "input_mask": None,
            "weight": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7578125,
                high=1.1953125,
                mean=0.9754,
                std=0.07322,
            ),
            "bias": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.671875,
                high=-0.0263671875,
                mean=-0.2219,
                std=0.07863,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "inplace": False,
            "num_out_blocks": -1,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_555_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:555 x4
    pytest.param(
        ["utils.py:555"],
        (
            T(
                (1, 1, 256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=99.5,
                mean=2.009,
                std=15.42,
            ),
        ),
        {
            "num_groups": 32,
            "epsilon": 1e-05,
            "input_mask": None,
            "weight": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7578125,
                high=1.1953125,
                mean=0.9754,
                std=0.07322,
            ),
            "bias": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.671875,
                high=-0.0263671875,
                mean=-0.2219,
                std=0.07863,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "inplace": False,
            "num_out_blocks": -1,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_555_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:555 x4
    pytest.param(
        ["utils.py:555"],
        (
            T(
                (1, 1, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-65.5,
                high=61.5,
                mean=-8.404,
                std=16.76,
            ),
        ),
        {
            "num_groups": 32,
            "epsilon": 1e-05,
            "input_mask": None,
            "weight": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7578125,
                high=1.1953125,
                mean=0.9754,
                std=0.07322,
            ),
            "bias": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.671875,
                high=-0.0263671875,
                mean=-0.2219,
                std=0.07863,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "inplace": False,
            "num_out_blocks": -1,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_555_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:555 x4
    pytest.param(
        ["utils.py:555"],
        (
            T(
                (1, 1, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-114.5,
                high=99.0,
                mean=-7.724,
                std=21.48,
            ),
        ),
        {
            "num_groups": 32,
            "epsilon": 1e-05,
            "input_mask": None,
            "weight": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7578125,
                high=1.1953125,
                mean=0.9754,
                std=0.07322,
            ),
            "bias": T(
                (1, 1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.671875,
                high=-0.0263671875,
                mean=-0.2219,
                std=0.07863,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "inplace": False,
            "num_out_blocks": -1,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_555_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_group_norm(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "group_norm" in HOST_OPS or all(f"group_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("group_norm or all its call sites are in RETINANET_HOST_OPS")
    check_call("group_norm", device, args, kwargs, device_error)
