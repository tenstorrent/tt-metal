# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``conv_transpose2d`` call of Vanilla UNet (1x3x480x640, 4 levels, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/segmentation/vanilla_unet/quasar/tests/ops/test_conv_transpose2d.py
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import DEVICE, T, check_call
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:102 x1
    pytest.param(
        ["model.py:102"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.84375,
                mean=0.2226,
                std=0.5394,
            ),
            "weight_tensor": T(
                (512, 256, 2, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.09228515625,
                high=0.07763671875,
                mean=-9.071e-05,
                std=0.02082,
            ),
            "bias_tensor": T(
                (1, 1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.0615234375,
                high=0.056884765625,
                mean=-0.001382,
                std=0.02732,
            ),
            "in_channels": 512,
            "out_channels": 256,
            "kernel_size": (
                2,
                2,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                0,
                0,
            ),
            "batch_size": 1,
            "input_height": 30,
            "input_width": 40,
            "conv_config": ttnn.Conv2dConfig(
                config_tensors_in_dram=True,
                deallocate_activation=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
            "device": DEVICE,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=30,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": False,
            "return_weights_and_bias": True,
        },
        None,
        id="model_102",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:102 x1
    pytest.param(
        ["model.py:102"],
        (),
        {
            "input_tensor": T(
                (1, 1, 4800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.65625,
                mean=0.09656,
                std=0.2268,
            ),
            "weight_tensor": T(
                (256, 128, 2, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.0947265625,
                high=0.0927734375,
                mean=-5.024e-05,
                std=0.02847,
            ),
            "bias_tensor": T(
                (1, 1, 1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.06298828125,
                high=0.06689453125,
                mean=0.003433,
                std=0.03102,
            ),
            "in_channels": 256,
            "out_channels": 128,
            "kernel_size": (
                2,
                2,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                0,
                0,
            ),
            "batch_size": 1,
            "input_height": 60,
            "input_width": 80,
            "conv_config": ttnn.Conv2dConfig(
                config_tensors_in_dram=True,
                deallocate_activation=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
            "device": DEVICE,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=60,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": False,
            "return_weights_and_bias": True,
        },
        None,
        id="model_102_2",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:102 x1
    pytest.param(
        ["model.py:102"],
        (),
        {
            "input_tensor": T(
                (1, 1, 19200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.234375,
                mean=0.1302,
                std=0.2525,
            ),
            "weight_tensor": T(
                (128, 64, 2, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.1328125,
                high=0.1328125,
                mean=-0.0003009,
                std=0.04106,
            ),
            "bias_tensor": T(
                (1, 1, 1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.1376953125,
                high=0.083984375,
                mean=-0.008255,
                std=0.04561,
            ),
            "in_channels": 128,
            "out_channels": 64,
            "kernel_size": (
                2,
                2,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                0,
                0,
            ),
            "batch_size": 1,
            "input_height": 120,
            "input_width": 160,
            "conv_config": ttnn.Conv2dConfig(
                config_tensors_in_dram=True,
                deallocate_activation=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "compute_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
            "device": DEVICE,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=120,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": False,
            "return_weights_and_bias": True,
        },
        None,
        id="model_102_3",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:102 x1
    pytest.param(
        ["model.py:102"],
        (),
        {
            "input_tensor": T(
                (1, 1, 76800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=5.0625,
                mean=0.1178,
                std=0.3326,
            ),
            "weight_tensor": T(
                (64, 32, 2, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.216796875,
                high=0.2333984375,
                mean=0.0005687,
                std=0.05898,
            ),
            "bias_tensor": T(
                (1, 1, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                None,
                low=-0.22265625,
                high=0.2275390625,
                mean=-0.01676,
                std=0.09818,
            ),
            "in_channels": 64,
            "out_channels": 32,
            "kernel_size": (
                2,
                2,
            ),
            "stride": (
                2,
                2,
            ),
            "padding": (
                0,
                0,
            ),
            "batch_size": 1,
            "input_height": 240,
            "input_width": 320,
            "conv_config": ttnn.Conv2dConfig(
                config_tensors_in_dram=True,
                deallocate_activation=True,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                weights_dtype=ttnn.DataType.BFLOAT16,
            ),
            "compute_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
            "device": DEVICE,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=240,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "return_output_dim": False,
            "return_weights_and_bias": True,
        },
        None,
        id="model_102_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 12 * 8192}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_conv_transpose2d(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "conv_transpose2d" in HOST_OPS or all(f"conv_transpose2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("conv_transpose2d or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("conv_transpose2d", device, args, kwargs, device_error)
