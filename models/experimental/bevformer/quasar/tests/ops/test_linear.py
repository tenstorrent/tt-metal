# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.283,
                std=0.2823,
            ),
            T(
                (64, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.78125,
                high=0.859375,
                mean=-0.001687,
                std=0.2011,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.283203125,
                high=0.388671875,
                mean=0.006605,
                std=0.1509,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":2,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":1452,"per_core_N":2,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x36
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.283,
                std=0.2823,
            ),
            T(
                (64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5078125,
                high=0.427734375,
                mean=-0.0004051,
                std=0.09397,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5,
                high=0.455078125,
                mean=-0.003609,
                std=0.148,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":2,"out_block_h":10,"out_block_w":4,"out_subblock_h":2,"out_subblock_w":4,"per_core_M":2900,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.453125,
                mean=0.128,
                std=0.2255,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0625,
                high=1.0625,
                mean=-0.0001299,
                std=0.192,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2431640625,
                high=0.328125,
                mean=-0.001067,
                std=0.144,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":1452,"per_core_N":2,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            T(
                (256, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.76171875,
                high=0.77734375,
                mean=-0.00108,
                std=0.1351,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.48046875,
                high=0.337890625,
                mean=-0.004082,
                std=0.149,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":364,"per_core_N":4,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.50390625,
                high=0.44921875,
                mean=3.845e-05,
                std=0.06847,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6328125,
                high=0.51171875,
                mean=0.008256,
                std=0.1566,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":4,"out_block_h":5,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":8,"per_core_M":725,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x24
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.828125,
                mean=0.2094,
                std=0.3561,
            ),
            T(
                (128, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07177734375,
                high=0.08740234375,
                mean=1.519e-05,
                std=0.01378,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.31640625,
                high=0.291015625,
                mean=0.004064,
                std=0.1008,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":4,"out_block_h":5,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":8,"per_core_M":725,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.203125,
                mean=0.151,
                std=0.2231,
            ),
            T(
                (512, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.875,
                high=0.81640625,
                mean=6.065e-06,
                std=0.1329,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.39453125,
                high=0.349609375,
                mean=-0.0158,
                std=0.1447,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":16,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":364,"per_core_N":4,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        },
        None,
        id="tt_common_608_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 5800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.74609375,
                high=0.64453125,
                mean=-0.0004552,
                std=0.09691,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.365234375,
                high=0.4921875,
                mean=0.007836,
                std=0.1454,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":16,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":92,"per_core_N":8,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 5800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            T(
                (512, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.310546875,
                high=0.3203125,
                mean=-6.131e-05,
                std=0.0485,
            ),
        ),
        {
            "bias": T(
                (1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.49609375,
                high=0.51171875,
                mean=0.007528,
                std=0.1446,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":4,"out_block_h":7,"out_block_w":16,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":182,"per_core_N":16,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x24
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.328125,
                mean=0.2358,
                std=0.388,
            ),
            T(
                (256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.057861328125,
                high=0.06005859375,
                mean=-5.278e-06,
                std=0.009766,
            ),
        ),
        {
            "bias": T(
                (1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.34765625,
                high=0.314453125,
                mean=-0.002364,
                std=0.1014,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":4,"out_block_h":7,"out_block_w":16,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":182,"per_core_N":16,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.34375,
                mean=0.1408,
                std=0.2216,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71484375,
                high=0.546875,
                mean=0.0001034,
                std=0.09527,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.490234375,
                high=0.5078125,
                mean=-0.002034,
                std=0.1639,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":92,"per_core_N":8,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 1450, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            T(
                (1024, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.4375,
                high=0.443359375,
                mean=0.0001223,
                std=0.06851,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.51171875,
                high=0.453125,
                mean=0.002393,
                std=0.1519,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":4,"out_block_h":2,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":46,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:617 x12
    pytest.param(
        ["tt_common.py:617"],
        (
            T(
                (1, 1, 1450, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            T(
                (1024, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.244140625,
                high=0.2265625,
                mean=-2.695e-06,
                std=0.03409,
            ),
        ),
        {
            "bias": T(
                (1, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.515625,
                high=0.62890625,
                mean=0.001288,
                std=0.1514,
            ),
            "activation": None,
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "core_grid": ttnn.CoreGrid(x=2, y=1),
        },
        None,
        id="tt_common_617",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:617 x24
    pytest.param(
        ["tt_common.py:617"],
        (
            T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.671875,
                mean=0.238,
                std=0.3689,
            ),
            T(
                (512, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.046875,
                high=0.047119140625,
                mean=-1.223e-06,
                std=0.006829,
            ),
        ),
        {
            "bias": T(
                (1, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.380859375,
                high=0.416015625,
                mean=-0.001537,
                std=0.1002,
            ),
            "activation": None,
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "core_grid": ttnn.CoreGrid(x=2, y=1),
        },
        None,
        id="tt_common_617_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.140625,
                mean=0.1443,
                std=0.2197,
            ),
            T(
                (2048, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.49609375,
                high=0.478515625,
                mean=-0.0001021,
                std=0.06725,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.470703125,
                high=0.4765625,
                mean=-0.00104,
                std=0.1473,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":4,"out_block_h":2,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":46,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_13",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.234375,
                mean=0.1807,
                std=0.2346,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.384765625,
                high=0.40234375,
                mean=-0.0003526,
                std=0.08851,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.244140625,
                high=0.28125,
                mean=0.005529,
                std=0.1015,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":16,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":364,"per_core_N":8,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_14",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1731,
                std=0.2298,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.404296875,
                high=0.412109375,
                mean=-0.000257,
                std=0.08839,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.33984375,
                high=0.310546875,
                mean=0.001929,
                std=0.1032,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":92,"per_core_N":8,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_15",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:608 x12
    pytest.param(
        ["tt_common.py:608"],
        (
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9375,
                mean=0.176,
                std=0.2266,
            ),
            T(
                (2048, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.412109375,
                high=0.390625,
                mean=-6.524e-05,
                std=0.08836,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.251953125,
                high=0.255859375,
                mean=0.008787,
                std=0.0928,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":24,"per_core_N":8,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_608_16",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 1, 18),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.59375,
                high=1.484375,
                mean=-0.1571,
                std=0.7007,
            ),
            T(
                (18, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2353515625,
                high=0.2353515625,
                mean=0.002629,
                std=0.1383,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.23046875,
                high=0.2353515625,
                mean=0.01694,
                std=0.139,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":1,"out_block_h":1,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":1,"per_core_N":2,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0859375,
                mean=0.191,
                std=0.2607,
            ),
            T(
                (128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.08837890625,
                high=0.08837890625,
                mean=-0.0001174,
                std=0.051,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.08837890625,
                high=0.08642578125,
                mean=-0.005467,
                std=0.05212,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":4,"out_block_h":1,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x3
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.8125,
                high=8.1875,
                mean=0.001048,
                std=1.414,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1083984375,
                high=0.1083984375,
                mean=-0.0004693,
                std=0.06248,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":5,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1250,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=10.0625,
                mean=0.00139,
                std=1.581,
            ),
            T(
                (512, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.09619140625,
                high=0.1005859375,
                mean=-8.213e-05,
                std=0.02207,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.0,
                mean=-1.865e-08,
                std=2.381,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":5,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":1250,"per_core_N":2,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=10.0625,
                mean=0.00139,
                std=1.581,
            ),
            T(
                (512, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.455078125,
                high=0.48828125,
                mean=-2.502e-06,
                std=0.1113,
            ),
        ),
        {
            "bias": T((1, 64), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":628,"per_core_N":2,"untilize_out":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x4
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-11.4375,
                high=9.5,
                mean=0.1992,
                std=2.242,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.05419921875,
                high=0.05419921875,
                mean=0.0001257,
                std=0.03122,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":5,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1250,"per_core_N":4,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (6, 30825, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.875,
                mean=0.006854,
                std=2.41,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1083984375,
                high=0.1083984375,
                mean=0.000262,
                std=0.06265,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":8,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":5784,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.63e-05,
                std=0.9996,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.515625,
                high=0.49609375,
                mean=-0.0004412,
                std=0.1123,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":6,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1878,"per_core_N":4,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.63e-05,
                std=0.9996,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.453125,
                high=0.494140625,
                mean=-0.0004728,
                std=0.1063,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.0,
                high=8.0,
                mean=-3.356e-08,
                std=4.377,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":6,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1878,"per_core_N":8,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.65625,
                high=5.03125,
                mean=-1.22e-05,
                std=0.9997,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=2.056e-05,
                std=0.03609,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.061767578125,
                mean=-0.003062,
                std=0.03593,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":8,"out_block_h":5,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1250,"per_core_N":8,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 40000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.84375,
                mean=0.2209,
                std=0.3361,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=-5.193e-05,
                std=0.02552,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.04345703125,
                high=0.0439453125,
                mean=0.003344,
                std=0.02509,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":5,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":1250,"per_core_N":4,"transpose_mcast":false}'
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x2
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.40625,
                high=6.09375,
                mean=-0.005858,
                std=1.417,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.326171875,
                high=0.337890625,
                mean=-0.0001885,
                std=0.05518,
            ),
        ),
        {
            "bias": T((1, 512), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":1,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_144",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x8
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=5.375,
                mean=1.617e-07,
                std=0.9999,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0001667,
                std=0.03611,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.003286,
                std=0.037,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":1,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_144_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.3125,
                high=6.3125,
                mean=-0.0008721,
                std=1.417,
            ),
            T(
                (256, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1201171875,
                high=0.1064453125,
                mean=0.0002346,
                std=0.03114,
            ),
        ),
        {
            "bias": T((1, 32), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":1,"out_subblock_h":1,"out_subblock_w":1,"per_core_M":16,"per_core_N":1,"untilize_out":false}'
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.3125,
                high=6.3125,
                mean=-0.0008721,
                std=1.417,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.232421875,
                high=0.2177734375,
                mean=0.0005943,
                std=0.05681,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.0,
                mean=-1.865e-08,
                std=2.39,
            ),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":2,"out_subblock_h":1,"out_subblock_w":2,"per_core_M":16,"per_core_N":2,"untilize_out":false}'
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_13",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x2
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.1875,
                high=3.484375,
                mean=0.05445,
                std=0.8922,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1083984375,
                high=0.1083984375,
                mean=-0.0005618,
                std=0.06254,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":1,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_14",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x2
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=5.375,
                mean=7.42e-06,
                std=0.9998,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-1.162e-05,
                std=0.03609,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0002229,
                std=0.03661,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":8,"out_block_h":1,"out_block_w":8,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":8,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_144_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x2
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.5,
                mean=0.231,
                std=0.3351,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=8.083e-05,
                std=0.02551,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.0439453125,
                mean=-0.0004424,
                std=0.02522,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":1,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_144_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x4
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=5.375,
                mean=1.617e-07,
                std=0.9999,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-4.4e-06,
                std=0.03607,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.0625,
                mean=-0.002003,
                std=0.03722,
            ),
            "dtype": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":{"op_type":4,"param":[]},"in0_block_w":8,"out_block_h":1,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":29,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_144_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:144 x4
    pytest.param(
        ["tt_common.py:144"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.09375,
                mean=0.1109,
                std=0.1503,
            ),
            T(
                (256, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.46875,
                high=0.46875,
                mean=-0.0004744,
                std=0.2259,
            ),
        ),
        {
            "bias": T(
                (1, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.376953125,
                high=0.421875,
                mean=-0.007073,
                std=0.2548,
            ),
            "dtype": ttnn.DataType.FLOAT32,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCast1DProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"gather_in0":false,"hop_cores":[],"in0_block_w":8,"mcast_in0":false,"num_global_cb_receivers":1,"out_block_h":4,"out_block_w":1,"out_subblock_h":1,"out_subblock_w":1,"per_core_M":16,"per_core_N":1,"untilize_out":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
        },
        None,
        id="tt_common_144_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:222 x1
    pytest.param(
        ["tt_common.py:222"],
        (
            T(
                (2, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.71875,
                high=8.75,
                mean=0.0002942,
                std=1.217,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1083984375,
                high=0.1083984375,
                mean=-0.0004693,
                std=0.06248,
            ),
        ),
        {
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "program_config": ttnn._ttnn.operations.experimental.quasar.MatmulMultiCoreReuseMultiCastProgramConfig.from_json(
                '{"allowed_worker_cores":null,"compute_with_storage_grid_size":{"x":2,"y":1},"fuse_batch":true,"fused_activation":null,"in0_block_w":8,"out_block_h":5,"out_block_w":4,"out_subblock_h":1,"out_subblock_w":4,"per_core_M":2500,"per_core_N":4,"transpose_mcast":false}'
            ),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="tt_common_222_15",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
