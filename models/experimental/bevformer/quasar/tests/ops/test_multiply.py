# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``multiply`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_multiply.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:223 x4, models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:224 x4, models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:226 x4
    pytest.param(
        ["tt_point_sampling_3d_2d.py:223", "tt_point_sampling_3d_2d.py:224", "tt_point_sampling_3d_2d.py:226"],
        (
            T(
                (1, 1, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.944000244140625,
                high=50.94400405883789,
                mean=1.335e-07,
                std=29.56,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1469.2177734375,
                high=1505.5845947265625,
                mean=50.2,
                std=795.7,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_point_sampling_3d_2d_223",
    ),
    # models/experimental/bevformer/quasar/tt/tt_head.py:104 x2
    pytest.param(
        ["tt_head.py:104"],
        (
            T(
                (1, 1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007704322692006826,
                high=0.9942394495010376,
                mean=0.5036,
                std=0.2612,
            ),
            T(
                (1, 1, 1, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[8.0, 102.4000015258789],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_head_104",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:193 x2
    pytest.param(
        ["tt_nms_free_coder.py:193"],
        (
            T((1, 1, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.74609375]),
            0.015625,
        ),
        {},
        None,
        id="tt_nms_free_coder_193",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:206 x2
    pytest.param(
        ["tt_nms_free_coder.py:206"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            0.0625,
        ),
        {},
        None,
        id="tt_nms_free_coder_206",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:207 x10
    pytest.param(
        ["tt_nms_free_coder.py:207"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.000728607177734375],
            ),
            T(
                (1, 32, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.0,
                high=32.0,
                mean=16.5,
                std=9.381,
                integral=True,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_207",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:219 x10
    pytest.param(
        ["tt_nms_free_coder.py:219"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.000728607177734375],
            ),
            T((1, 1, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[16.0]),
        ),
        {},
        None,
        id="tt_nms_free_coder_219",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:206 x2
    pytest.param(
        ["tt_nms_free_coder.py:206"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            0.001953125,
        ),
        {},
        None,
        id="tt_nms_free_coder_206_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:206 x2
    pytest.param(
        ["tt_nms_free_coder.py:206"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            6.103515625e-05,
        ),
        {},
        None,
        id="tt_nms_free_coder_206_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:206 x2
    pytest.param(
        ["tt_nms_free_coder.py:206"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            1.9073486328125e-06,
        ),
        {},
        None,
        id="tt_nms_free_coder_206_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:206 x2
    pytest.param(
        ["tt_nms_free_coder.py:206"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            5.960464477539063e-08,
        ),
        {},
        None,
        id="tt_nms_free_coder_206_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:232 x2
    pytest.param(
        ["tt_nms_free_coder.py:232"],
        (
            T((1, 1, 320, 320), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((1, 1, 320, 320), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_nms_free_coder_232",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:342 x2
    pytest.param(
        ["tt_nms_free_coder.py:342"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.07681109011173248,
                high=1.0355286598205566,
                mean=0.3955,
                std=0.1654,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_nms_free_coder_342",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:188 x1
    pytest.param(
        ["tt_perception_transformer.py:188"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=4.5625,
                mean=-4.584e-06,
                std=0.9999,
            ),
            T((1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_perception_transformer_188",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_multiply(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "multiply" in HOST_OPS or all(f"multiply@{site}" in HOST_OPS for site in sites):
        pytest.skip("multiply or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("multiply", device, args, kwargs, device_error)
