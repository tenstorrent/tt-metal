# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``layer_norm`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_layer_norm.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:465 x12, models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:487 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:465", "ttnn_optimized_sharded_vit_quasar.py:487"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.0,
                high=9.125,
                mean=0.008927,
                std=0.9325,
            ),
        ),
        {
            "weight": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.029052734375,
                high=0.2265625,
                mean=0.1293,
                std=0.04134,
            ),
            "bias": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1357421875,
                high=0.1982421875,
                mean=0.01351,
                std=0.03036,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_465",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:551 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:551"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1136.0,
                high=1760.0,
                mean=-0.07509,
                std=16.91,
            ),
        ),
        {
            "weight": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.006744384765625,
                high=1.390625,
                mean=0.9146,
                std=0.1205,
            ),
            "bias": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.251953125,
                high=0.318359375,
                mean=-0.01947,
                std=0.03926,
            ),
            "epsilon": 1e-12,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": None,
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_551",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_layer_norm(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "layer_norm" in HOST_OPS or all(f"layer_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("layer_norm or all its call sites are in VIT_HOST_OPS")
    check_call("layer_norm", device, args, kwargs, device_error)
