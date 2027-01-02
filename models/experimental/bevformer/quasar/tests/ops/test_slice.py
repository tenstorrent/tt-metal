# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_slice.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:216 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:216"],
        (
            T(
                (1, 6, 9, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1469.2177734375,
                high=1600.0,
                mean=70.25,
                std=629.5,
            ),
            [0, 0, 0, 0],
            [1, 6, 1, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_216",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:216 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:216"],
        (
            T(
                (1, 6, 9, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1469.2177734375,
                high=1600.0,
                mean=70.25,
                std=629.5,
            ),
            [0, 0, 1, 0],
            [1, 6, 2, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_216_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:216 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:216"],
        (
            T(
                (1, 6, 9, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1469.2177734375,
                high=1600.0,
                mean=70.25,
                std=629.5,
            ),
            [0, 0, 2, 0],
            [1, 6, 3, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_216_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:216 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:216"],
        (
            T(
                (1, 6, 9, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1469.2177734375,
                high=1600.0,
                mean=70.25,
                std=629.5,
            ),
            [0, 0, 3, 0],
            [1, 6, 4, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_216_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:240 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:240"],
        (
            T((6, 1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            [0, 0, 0, 0],
            [6, 1, 40000, 1],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_spatial_cross_attention_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:581 x12
    pytest.param(
        ["tt_common.py:581"],
        (
            T(
                (1, 232, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.5,
                mean=0.1691,
                std=0.2317,
            ),
            [0, 0, 0, 0],
            [1, 232, 400, 256],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_common_581",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:581 x12
    pytest.param(
        ["tt_common.py:581"],
        (
            T(
                (1, 116, 200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.234375,
                mean=0.1807,
                std=0.2346,
            ),
            [0, 0, 0, 0],
            [1, 116, 200, 512],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_common_581_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:581 x12
    pytest.param(
        ["tt_common.py:581"],
        (
            T(
                (1, 58, 100, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1731,
                std=0.2298,
            ),
            [0, 0, 0, 0],
            [1, 58, 100, 1024],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_common_581_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 139200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1809,
                std=0.2349,
            ),
            [0, 0, 0, 0],
            [1, 1, 23200, 512],
        ),
        {},
        None,
        id="tt_fpn_157",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 34800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.421875,
                mean=0.1733,
                std=0.2301,
            ),
            [0, 0, 0, 0],
            [1, 1, 5800, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 8700, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9375,
                mean=0.1762,
                std=0.2269,
            ),
            [0, 0, 0, 0],
            [1, 1, 1450, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:192 x12
    pytest.param(
        ["tt_fpn.py:192"],
        (
            T(
                (1, 58, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            [0, 0, 0, 0],
            [1, 58, 100, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_fpn_192",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:192 x12
    pytest.param(
        ["tt_fpn.py:192"],
        (
            T(
                (1, 116, 200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05644,
                std=1.237,
            ),
            [0, 0, 0, 0],
            [1, 116, 200, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_fpn_192_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 139200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1809,
                std=0.2349,
            ),
            [0, 0, 23200, 0],
            [1, 1, 46400, 512],
        ),
        {},
        None,
        id="tt_fpn_157_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 34800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.421875,
                mean=0.1733,
                std=0.2301,
            ),
            [0, 0, 5800, 0],
            [1, 1, 11600, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 8700, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9375,
                mean=0.1762,
                std=0.2269,
            ),
            [0, 0, 1450, 0],
            [1, 1, 2900, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 139200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1809,
                std=0.2349,
            ),
            [0, 0, 46400, 0],
            [1, 1, 69600, 512],
        ),
        {},
        None,
        id="tt_fpn_157_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 34800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.421875,
                mean=0.1733,
                std=0.2301,
            ),
            [0, 0, 11600, 0],
            [1, 1, 17400, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 8700, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9375,
                mean=0.1762,
                std=0.2269,
            ),
            [0, 0, 2900, 0],
            [1, 1, 4350, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 139200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1809,
                std=0.2349,
            ),
            [0, 0, 69600, 0],
            [1, 1, 92800, 512],
        ),
        {},
        None,
        id="tt_fpn_157_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 34800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.421875,
                mean=0.1733,
                std=0.2301,
            ),
            [0, 0, 17400, 0],
            [1, 1, 23200, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:157 x2
    pytest.param(
        ["tt_fpn.py:157"],
        (
            T(
                (1, 1, 8700, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9375,
                mean=0.1762,
                std=0.2269,
            ),
            [0, 0, 4350, 0],
            [1, 1, 5800, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:180 x2
    pytest.param(
        ["tt_decoder.py:180"],
        (
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9941136240959167,
                mean=0.5015,
                std=0.2611,
            ),
            [0, 0, 0],
            [1, 900, 2],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_decoder_180",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:188 x2
    pytest.param(
        ["tt_decoder.py:188"],
        (
            T(
                (1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.56640625,
                high=2.455078125,
                mean=-0.09985,
                std=0.6441,
            ),
            [0, 0, 0],
            [1, 900, 3],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_decoder_188",
    ),
    # models/experimental/bevformer/quasar/tt/tt_head.py:100 x2
    pytest.param(
        ["tt_head.py:100"],
        (
            T(
                (1, 1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=5.375,
                mean=1.617e-07,
                std=0.9999,
            ),
            [0, 0, 0, 0],
            [1, 1, 900, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_head_100",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:157 x4
    pytest.param(
        ["tt_bevformer.py:157"],
        (
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            [0, 0, 0, 0],
            [1, 1, 900, 10],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_bevformer_157",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:191 x2
    pytest.param(
        ["tt_nms_free_coder.py:191"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2890625,
                mean=0.8627,
                std=0.1008,
            ),
            [0, 0, 0, 299],
            [1, 1, 1, 300],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_191",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:100 x2
    pytest.param(
        ["tt_nms_free_coder.py:100"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.2861328125,
                mean=0.02696,
                std=0.1511,
            ),
            [0, 0, 0],
            [1, 300, 1],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_100",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:234 x2
    pytest.param(
        ["tt_nms_free_coder.py:234"],
        (
            T(
                (1, 1, 1, 320),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=319.0,
                mean=159.5,
                std=92.52,
                integral=True,
            ),
            [0, 0, 0, 0],
            [1, 1, 1, 300],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_234",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:303 x2
    pytest.param(
        ["tt_nms_free_coder.py:303"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.01801,
                std=4.723,
            ),
            [0, 0, 0],
            [1, 300, 32],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_303",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:303 x2
    pytest.param(
        ["tt_nms_free_coder.py:303"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.01801,
                std=4.723,
            ),
            [0, 0, 32],
            [1, 300, 64],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_303_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:307 x2
    pytest.param(
        ["tt_nms_free_coder.py:307"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.1442,
                std=6.695,
            ),
            [0, 0, 0],
            [1, 300, 9],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_307",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:315 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:342 x2
    pytest.param(
        ["tt_nms_free_coder.py:315", "tt_nms_free_coder.py:342"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 2],
            [1, 300, 3],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_315",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:342 x2
    pytest.param(
        ["tt_nms_free_coder.py:342"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 5],
            [1, 300, 6],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_342",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:343 x2
    pytest.param(
        ["tt_nms_free_coder.py:343"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 0],
            [1, 300, 2],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_343",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:343 x2
    pytest.param(
        ["tt_nms_free_coder.py:343"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 3],
            [1, 300, 9],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_343_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:315 x2
    pytest.param(
        ["tt_nms_free_coder.py:315"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 0],
            [1, 300, 1],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_315_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:315 x2
    pytest.param(
        ["tt_nms_free_coder.py:315"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.5128,
                std=12.62,
            ),
            [0, 0, 1],
            [1, 300, 2],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_nms_free_coder_315_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:227 x1
    pytest.param(
        ["tt_temporal_self_attention.py:227"],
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
            [0, 0, 0],
            [1, 40000, 256],
            [1, 1, 1],
        ),
        {},
        None,
        id="tt_temporal_self_attention_227",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "slice" in HOST_OPS or all(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
