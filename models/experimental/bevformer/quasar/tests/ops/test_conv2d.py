# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``conv2d`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_conv2d.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import DEVICE, T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x26
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.09375,
                mean=0.2667,
                std=0.4306,
            ),
            "weight_tensor": T(
                (64, 64, 3, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.45464038848876953,
                high=0.40660861134529114,
                mean=-0.0004042,
                std=0.06354,
            ),
            "bias_tensor": T(
                (1, 1, 1, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.5108781456947327,
                high=0.41812631487846375,
                mean=0.01268,
                std=0.1447,
            ),
            "device": DEVICE,
            "in_channels": 64,
            "out_channels": 64,
            "input_height": 232,
            "input_width": 400,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
                deallocate_activation=True,
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x26
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.9375,
                mean=0.1898,
                std=0.3165,
            ),
            "weight_tensor": T(
                (128, 128, 3, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.25141051411628723,
                high=0.26281651854515076,
                mean=-0.0001741,
                std=0.04744,
            ),
            "bias_tensor": T(
                (1, 1, 1, 128),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.3626354932785034,
                high=0.4666300415992737,
                mean=-0.005462,
                std=0.1409,
            ),
            "device": DEVICE,
            "in_channels": 128,
            "out_channels": 128,
            "input_height": 116,
            "input_width": 200,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
                deallocate_activation=True,
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x26
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.140625,
                mean=0.25,
                std=0.4062,
            ),
            "weight_tensor": T(
                (27, 256, 3, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.16896793246269226,
                high=0.16996711492538452,
                mean=-0.0001816,
                std=0.04002,
            ),
            "bias_tensor": T(
                (1, 1, 1, 27), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, None, choices=[0.0, 2.5999999046325684]
            ),
            "device": DEVICE,
            "in_channels": 256,
            "out_channels": 27,
            "input_height": 58,
            "input_width": 100,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": ttnn.DataType.BFLOAT16,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x26
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.109375,
                mean=0.2581,
                std=0.3906,
            ),
            "weight_tensor": T(
                (27, 512, 3, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.15876878798007965,
                high=0.20948052406311035,
                mean=2.188e-05,
                std=0.04011,
            ),
            "bias_tensor": T(
                (1, 1, 1, 27), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, None, choices=[0.0, 2.5999999046325684]
            ),
            "device": DEVICE,
            "in_channels": 512,
            "out_channels": 27,
            "input_height": 29,
            "input_width": 50,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": ttnn.DataType.BFLOAT16,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x13
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1484800, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-81.5,
                high=83.5,
                mean=0.1259,
                std=11.9,
            ),
            "weight_tensor": T(
                (64, 8, 7, 7),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.007185999304056168,
                high=0.007171989418566227,
                mean=-6.691e-06,
                std=0.0008316,
            ),
            "bias_tensor": T(
                (1, 1, 1, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.5430799722671509,
                high=0.2994484305381775,
                mean=-0.0006609,
                std=0.149,
            ),
            "device": DEVICE,
            "in_channels": 8,
            "out_channels": 64,
            "input_height": 928,
            "input_width": 1600,
            "batch_size": 1,
            "kernel_size": (
                7,
                7,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                3,
                3,
            ),
            "conv_config": ttnn.Conv2dConfig(
                activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
                deallocate_activation=True,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x13
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.0,
                high=5.1875,
                mean=-0.09152,
                std=1.415,
            ),
            "weight_tensor": T(
                (256, 256, 3, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.140625,
                high=0.142578125,
                mean=2.709e-05,
                std=0.02944,
            ),
            "bias_tensor": T(
                (1, 1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.251953125,
                high=0.265625,
                mean=-0.002172,
                std=0.09581,
            ),
            "device": DEVICE,
            "in_channels": 256,
            "out_channels": 256,
            "input_height": 116,
            "input_width": 200,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                deallocate_activation=True,
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x13
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05644,
                std=1.237,
            ),
            "weight_tensor": T(
                (256, 256, 3, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.1494140625,
                high=0.140625,
                mean=-5.531e-05,
                std=0.02949,
            ),
            "bias_tensor": T(
                (1, 1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.32421875,
                high=0.302734375,
                mean=-0.005362,
                std=0.1026,
            ),
            "device": DEVICE,
            "in_channels": 256,
            "out_channels": 256,
            "input_height": 58,
            "input_width": 100,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                deallocate_activation=True,
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x13
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            "weight_tensor": T(
                (256, 256, 3, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.1416015625,
                high=0.1298828125,
                mean=3.452e-06,
                std=0.02945,
            ),
            "bias_tensor": T(
                (1, 1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.2470703125,
                high=0.255859375,
                mean=0.01156,
                std=0.09877,
            ),
            "device": DEVICE,
            "in_channels": 256,
            "out_channels": 256,
            "input_height": 29,
            "input_width": 50,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                deallocate_activation=True,
                output_layout=ttnn.Layout.ROW_MAJOR,
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:645 x13
    pytest.param(
        ["tt_common.py:645"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.03125,
                high=4.8125,
                mean=-0.00902,
                std=1.474,
            ),
            "weight_tensor": T(
                (256, 256, 3, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.1396484375,
                high=0.1376953125,
                mean=-2.927e-06,
                std=0.02941,
            ),
            "bias_tensor": T(
                (1, 1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.330078125,
                high=0.318359375,
                mean=-0.01088,
                std=0.1001,
            ),
            "device": DEVICE,
            "in_channels": 256,
            "out_channels": 256,
            "input_height": 29,
            "input_width": 50,
            "batch_size": 1,
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                1,
                1,
            ),
            "conv_config": ttnn.Conv2dConfig(
                reshard_if_not_optimal=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "groups": 1,
            "dtype": None,
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2
            ),
            "slice_config": None,
            "return_output_dim": True,
            "return_weights_and_bias": True,
        },
        None,
        id="tt_common_645_9",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_conv2d(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "conv2d" in HOST_OPS or all(f"conv2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("conv2d or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("conv2d", device, args, kwargs, device_error)
