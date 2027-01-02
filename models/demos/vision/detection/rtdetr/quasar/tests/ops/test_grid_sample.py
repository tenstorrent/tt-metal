# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``grid_sample`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_grid_sample.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:274 x1
    pytest.param(
        ["decoder.py:274"],
        (
            T(
                (8, 80, 80, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
                mean=-0.0186,
                std=0.377,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.188201904296875,
                high=1.1422958374023438,
                mean=-0.02352,
                std=0.6015,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_274",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:274 x1
    pytest.param(
        ["decoder.py:274"],
        (
            T(
                (8, 40, 40, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3828125,
                high=1.4296875,
                mean=-0.02463,
                std=0.3618,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1217155456542969,
                high=1.101059913635254,
                mean=-0.02244,
                std=0.5968,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_274_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:274 x1
    pytest.param(
        ["decoder.py:274"],
        (
            T(
                (8, 20, 20, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7265625,
                high=1.8125,
                mean=0.06613,
                std=0.455,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1567926406860352,
                high=1.1152477264404297,
                mean=-0.02637,
                std=0.5945,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_274_3",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_grid_sample(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "grid_sample" in HOST_OPS or all(f"grid_sample@{site}" in HOST_OPS for site in sites):
        pytest.skip("grid_sample or all its call sites are in RTDETR_HOST_OPS")
    check_call("grid_sample", device, args, kwargs, device_error)
