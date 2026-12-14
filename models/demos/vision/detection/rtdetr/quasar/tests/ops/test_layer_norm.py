# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``layer_norm`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_layer_norm.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:607 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:617 x1
    pytest.param(
        ["encoder.py:607", "encoder.py:617"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.265625,
                high=2.421875,
                mean=0.00463,
                std=0.732,
            ),
        ),
        {
            "epsilon": 1e-05,
            "weight": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.81640625,
                high=1.109375,
                mean=0.9456,
                std=0.04376,
            ),
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.40625,
                high=0.41796875,
                mean=0.001848,
                std=0.1443,
            ),
            "residual_input_tensor": T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.9375,
                mean=-0.1093,
                std=0.4491,
            ),
        },
        None,
        id="encoder_607",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:322 x1
    pytest.param(
        ["model.py:322"],
        (),
        {
            "input_tensor": T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.0625,
                high=4.15625,
                mean=-0.01212,
                std=0.425,
            ),
            "epsilon": 1e-05,
            "weight": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.486328125,
                high=1.1015625,
                mean=0.8296,
                std=0.09946,
            ),
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.57421875,
                high=0.5859375,
                mean=-0.003128,
                std=0.1691,
            ),
        },
        None,
        id="model_322",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:485 x1, models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:503 x1, models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:513 x1
    pytest.param(
        ["decoder.py:485", "decoder.py:503", "decoder.py:513"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-39.0,
                high=26.125,
                mean=0.1061,
                std=4.492,
            ),
        ),
        {
            "epsilon": 1e-05,
            "weight": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.61328125,
                high=1.046875,
                mean=0.827,
                std=0.08261,
            ),
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2490234375,
                high=0.306640625,
                mean=-0.003707,
                std=0.08374,
            ),
            "residual_input_tensor": T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.28125,
                high=4.28125,
                mean=-0.007908,
                std=0.7828,
            ),
        },
        None,
        id="decoder_485",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_layer_norm(device, sites, args, kwargs, device_error):
    if "layer_norm" in HOST_OPS or any(f"layer_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("layer_norm or its call site is in RTDETR_HOST_OPS")
    check_call("layer_norm", device, args, kwargs, device_error)
