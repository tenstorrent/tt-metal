# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``typecast`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_typecast.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:158 x2, models/experimental/vad/quasar/tt/tt_point_sampling.py:161 x2
    pytest.param(
        ["tt_point_sampling.py:158", "tt_point_sampling.py:161"],
        (
            T((1, 6, 400, 200), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.DataType.BFLOAT16,
        ),
        {},
        None,
        id="tt_point_sampling_158",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:227 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:227"],
        (
            T((6, 1, 10000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_227",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:306 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:306"],
        (
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3071.0,
                mean=2718.0,
                std=829.3,
                integral=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_306",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:308 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:308"],
        (
            T(
                (1, 1, 6, 3072),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_308",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:34 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:34"],
        (
            T(
                (1, 1, 6, 3072),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=9999.0,
                mean=7263.0,
                std=3184.0,
                integral=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_34",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:34 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:34"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=18431.0,
                mean=7461.0,
                std=5038.0,
                integral=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_34_2",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:352 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:352"],
        (
            T(
                (1, 6),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[954.0, 1439.0, 3040.0],
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_352",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:76 x2
    pytest.param(
        ["tt_utils.py:76"],
        (
            T(
                (6, 3072, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.2365,
                std=3.946,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_utils_76",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:76 x2
    pytest.param(
        ["tt_utils.py:76"],
        (
            T(
                (1, 300, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_utils_76_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:76 x2
    pytest.param(
        ["tt_utils.py:76"],
        (
            T(
                (1, 2000, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_utils_76_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:26 x2
    pytest.param(
        ["tt_nms_free_coder.py:26"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.890625,
                high=1.4296875,
                mean=1.028,
                std=0.1223,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_26",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:27 x2
    pytest.param(
        ["tt_nms_free_coder.py:27"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.UINT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=20,
                high=2900,
                unique=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_27",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:30 x2
    pytest.param(
        ["tt_nms_free_coder.py:30"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=20,
                high=2900,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_30",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:29 x2
    pytest.param(
        ["tt_nms_free_coder.py:29"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_29",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:46 x2
    pytest.param(
        ["tt_nms_free_coder.py:46"],
        (
            T(
                (100, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-16.875,
                high=15.75,
                mean=0.03496,
                std=2.729,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_46",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:46 x2
    pytest.param(
        ["tt_nms_free_coder.py:46"],
        (
            T(
                (100, 72),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.314453125,
                high=0.263671875,
                mean=-0.009809,
                std=0.08311,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_46_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:26 x2
    pytest.param(
        ["tt_nms_free_coder.py:26"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.05908203125,
                high=0.49609375,
                mean=0.1962,
                std=0.1061,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_26_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:27 x2
    pytest.param(
        ["tt_nms_free_coder.py:27"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.UINT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=299,
                unique=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_27_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:30 x2
    pytest.param(
        ["tt_nms_free_coder.py:30"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=299,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_30_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:29 x2
    pytest.param(
        ["tt_nms_free_coder.py:29"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_29_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:46 x2
    pytest.param(
        ["tt_nms_free_coder.py:46"],
        (
            T(
                (50, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.263671875,
                high=0.7265625,
                mean=0.4742,
                std=0.1165,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_46_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:46 x2
    pytest.param(
        ["tt_nms_free_coder.py:46"],
        (
            T(
                (50, 40),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.88671875,
                mean=0.4947,
                std=0.1639,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_46_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_typecast(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "typecast" in HOST_OPS or all(f"typecast@{site}" in HOST_OPS for site in sites):
        pytest.skip("typecast or all its call sites are in VAD_HOST_OPS")
    check_call("typecast", device, args, kwargs, device_error)
