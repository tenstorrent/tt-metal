# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``add`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_add.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:221 x4, models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:222 x4
    pytest.param(
        ["tt_point_sampling_3d_2d.py:221", "tt_point_sampling_3d_2d.py:222"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-76700.5,
                high=76700.5078125,
                mean=-1.104e-05,
                std=23560.0,
            ),
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-71069.484375,
                high=71069.4765625,
                mean=-1.05e-05,
                std=21770.0,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_221",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:226 x4
    pytest.param(
        ["tt_point_sampling_3d_2d.py:226"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3166.0,
                high=5698.80029296875,
                mean=595.1,
                std=2300.0,
            ),
            T((1, 6, 1, 256), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_point_sampling_3d_2d_226",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:919 x24
    pytest.param(
        ["tt_resnet.py:919"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.625,
                high=0.6875,
                mean=-0.001823,
                std=0.1313,
            ),
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.375,
                high=2.390625,
                mean=-0.01541,
                std=0.3315,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_resnet_919",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:919 x24
    pytest.param(
        ["tt_resnet.py:919"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5234375,
                high=0.4453125,
                mean=0.004245,
                std=0.1225,
            ),
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.296875,
                high=2.25,
                mean=0.01657,
                std=0.3476,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_resnet_919_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:919 x24
    pytest.param(
        ["tt_resnet.py:919"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.486328125,
                high=0.486328125,
                mean=-0.001652,
                std=0.1261,
            ),
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8515625,
                high=2.1875,
                mean=-0.003599,
                std=0.3489,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_resnet_919_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:919 x24
    pytest.param(
        ["tt_resnet.py:919"],
        (
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5390625,
                high=0.55859375,
                mean=-0.002242,
                std=0.1206,
            ),
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.9765625,
                high=2.21875,
                mean=0.006897,
                std=0.3518,
            ),
        ),
        {
            "dtype": ttnn.DataType.BFLOAT16,
            "activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_resnet_919_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:207 x12
    pytest.param(
        ["tt_fpn.py:207"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.6875,
                high=2.5625,
                mean=-0.0666,
                std=0.7404,
            ),
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.828125,
                mean=0.01021,
                std=1.104,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE",
        id="tt_fpn_207",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:207 x12
    pytest.param(
        ["tt_fpn.py:207"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.203125,
                high=2.5625,
                mean=-0.03503,
                std=0.5977,
            ),
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05639,
                std=1.236,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE",
        id="tt_fpn_207_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:201 x2
    pytest.param(
        ["tt_perception_transformer.py:201"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.21875,
                high=5.25,
                mean=-3.641e-06,
                std=1.0,
            ),
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.66015625,
                high=3.96875,
                mean=0.001017,
                std=1.0,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_201",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.40625,
                high=7.8125,
                mean=0.05197,
                std=2.031,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5,
                high=5.15625,
                mean=-0.03006,
                std=1.353,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_179",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.96875,
                high=6.5,
                mean=0.01861,
                std=1.781,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.21875,
                high=5.125,
                mean=-0.05707,
                std=1.439,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_179_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.46875,
                high=4.78125,
                mean=-0.009584,
                std=1.477,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.4375,
                high=5.4375,
                mean=-0.003167,
                std=1.437,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_179_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 375, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.15625,
                high=6.40625,
                mean=-0.1015,
                std=1.982,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.4375,
                mean=-0.04992,
                std=1.357,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_179_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:327 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:327"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39999.0,
                mean=24650.0,
                std=13200.0,
                integral=True,
            ),
            T((1, 1, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B",
        id="tt_spatial_cross_attention_327",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:338 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:338"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39999.0,
                mean=24650.0,
                std=13200.0,
                integral=True,
            ),
            T(
                (1, 1, 6, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 40000.0, 80000.0, 120000.0, 160000.0, 200000.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B",
        id="tt_spatial_cross_attention_338",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:356 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:356"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=9884.0,
                mean=3842.0,
                std=3229.0,
                integral=True,
            ),
            T(
                (1, 1, 6, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 10016.0, 20032.0, 30048.0, 40064.0, 50080.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B",
        id="tt_spatial_cross_attention_356",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:361 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:361"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-60095.0,
                high=47245.0,
                mean=-6830.0,
                std=23740.0,
                integral=True,
            ),
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[10015.0, 20031.0, 30047.0, 40063.0, 50079.0, 60095.0],
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_361",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:233 x2
    pytest.param(
        ["tt_temporal_self_attention.py:233"],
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
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.03125,
                high=4.625,
                mean=0.0007221,
                std=0.9971,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_233",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:641 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:641"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.0625,
                high=7.5625,
                mean=0.04677,
                std=1.491,
            ),
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.0,
                mean=0.00893,
                std=0.5352,
            ),
        ),
        {"dtype": ttnn.DataType.BFLOAT16, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_spatial_cross_attention_641",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:66 x2
    pytest.param(
        ["tt_decoder.py:66"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.65625,
                mean=-0.004986,
                std=0.9998,
            ),
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=4.5625,
                mean=-0.0008725,
                std=1.002,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_decoder_66",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:413 x2, models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:484 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:413", "tt_ms_deformable_attention.py:484"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.375,
                high=4.28125,
                mean=-1.361e-06,
                std=0.9999,
            ),
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=4.5625,
                mean=-0.0008725,
                std=1.002,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_413",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:187 x2
    pytest.param(
        ["tt_decoder.py:187"],
        (
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0259857177734375,
                high=0.04827880859375,
                mean=0.01136,
                std=0.01331,
            ),
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.879952907562256,
                high=5.129210948944092,
                mean=0.01153,
                std=1.397,
            ),
        ),
        {
            "input_tensor_b_activations": [
                ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDTANH, -11.512925148010254, 11.512925148010254)
            ]
        },
        None,
        id="tt_decoder_187",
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
                low=0.24057215452194214,
                high=101.11508178710938,
                mean=35.35,
                std=31.08,
            ),
            T(
                (1, 1, 1, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-51.20000076293945, -5.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_head_104",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:193 x2
    pytest.param(
        ["tt_nms_free_coder.py:193"],
        (
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
            1e-30,
        ),
        {},
        None,
        id="tt_nms_free_coder_193",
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
                choices=[0.73443603515625],
            ),
            T(
                (1, 32, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.000728607177734375,
                high=0.0233154296875,
                mean=0.01202,
                std=0.006835,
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
                choices=[0.73443603515625],
            ),
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.012386322021484375],
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_219",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:98 x4
    pytest.param(
        ["tt_nms_free_coder.py:98"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.2890625,
                mean=0.02698,
                std=0.1513,
            ),
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.00390625,
                high=0.00390625,
                mean=2.035e-06,
                std=0.0002316,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_98",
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
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:98 x4
    pytest.param(
        ["tt_nms_free_coder.py:98"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=0.02234,
                std=4.704,
            ),
            T(
                (1, 300, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-0.1220703125,
                high=0.125,
                mean=0.0001356,
                std=0.00805,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_98_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:44 x1
    pytest.param(
        ["tt_temporal_self_attention.py:44"],
        (
            T(
                (1, 40000, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0024999999441206455,
                high=0.9975000023841858,
                mean=0.5,
                std=0.2887,
            ),
            T(
                (1, 1, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0143967866897583, 0.0164185781031847],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::ROW_MAJOR, b DataType::FLOAT32 Layout::ROW_MAJOR, broadcast NONE",
        id="tt_temporal_self_attention_44",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_add(device, sites, args, kwargs, device_error):
    if "add" in HOST_OPS or any(f"add@{site}" in HOST_OPS for site in sites):
        pytest.skip("add or its call site is in BEVFORMER_HOST_OPS")
    check_call("add", device, args, kwargs, device_error)
