# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``layer_norm`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_layer_norm.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:47 x2
    pytest.param(
        ["tt_common.py:47"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.49609375,
                mean=0.07092,
                std=0.1073,
            ),
        ),
        {
            "weight": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "epsilon": 1e-05,
            "residual_input_tensor": None,
            "memory_config": None,
        },
        None,
        id="tt_common_47",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:47 x6
    pytest.param(
        ["tt_common.py:47"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.40625,
                high=4.65625,
                mean=-0.04089,
                std=1.066,
            ),
        ),
        {
            "weight": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "epsilon": 1e-05,
            "residual_input_tensor": T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.8125,
                high=8.1875,
                mean=0.001048,
                std=1.414,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_47_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:47 x4
    pytest.param(
        ["tt_common.py:47"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.6484375,
                high=1.6953125,
                mean=-0.003269,
                std=0.3358,
            ),
        ),
        {
            "weight": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "epsilon": 1e-05,
            "residual_input_tensor": T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.65625,
                mean=-0.004986,
                std=0.9998,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_47_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:47 x6
    pytest.param(
        ["tt_common.py:47"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.84375,
                high=7.28125,
                mean=0.014,
                std=1.34,
            ),
        ),
        {
            "weight": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "epsilon": 1e-05,
            "residual_input_tensor": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_common_47_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_layer_norm(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "layer_norm" in HOST_OPS or all(f"layer_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("layer_norm or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("layer_norm", device, args, kwargs, device_error)
