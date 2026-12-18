# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_slice.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:264 x2
    pytest.param(
        ["utils.py:264"],
        (
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=75.0,
                mean=2.221,
                std=4.845,
            ),
            [0, 0, 0, 0],
            [1, 128, 128, 256],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_264",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:264 x2
    pytest.param(
        ["utils.py:264"],
        (
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=33.0,
                mean=1.026,
                std=2.134,
            ),
            [0, 0, 0, 0],
            [1, 64, 64, 512],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_264_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:264 x2
    pytest.param(
        ["utils.py:264"],
        (
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=20.875,
                mean=0.6526,
                std=1.457,
            ),
            [0, 0, 0, 0],
            [1, 32, 32, 1024],
            [1, 2, 2, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_264_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:134 x2
    pytest.param(
        ["tt_postprocess.py:134"],
        (
            T(
                (1, 49104, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-3.40625,
                mean=-24.73,
                std=7.2,
            ),
            [0, 0, 0],
            [1, 36864, 91],
        ),
        {},
        None,
        id="tt_postprocess_134",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:135 x2
    pytest.param(
        ["tt_postprocess.py:135"],
        (
            T(
                (1, 49104, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=5.3125,
                mean=0.145,
                std=1.04,
            ),
            [0, 0, 0],
            [1, 36864, 4],
        ),
        {},
        None,
        id="tt_postprocess_135",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2
    pytest.param(
        ["tt_postprocess.py:195"],
        (
            T(
                (1, 1, 4, 36864),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            [0, 0, 0, 0],
            [1, 1, 2, 36864],
        ),
        {},
        None,
        id="tt_postprocess_195",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2
    pytest.param(
        ["tt_postprocess.py:196"],
        (
            T(
                (1, 1, 4, 36864),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            [0, 0, 2, 0],
            [1, 1, 4, 36864],
        ),
        {},
        "Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 9549824 B which is beyond max L1 size of 1572864 B",
        id="tt_postprocess_196",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:134 x2
    pytest.param(
        ["tt_postprocess.py:134"],
        (
            T(
                (1, 49104, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-3.40625,
                mean=-24.73,
                std=7.2,
            ),
            [0, 36864, 0],
            [1, 46080, 91],
        ),
        {},
        None,
        id="tt_postprocess_134_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:135 x2
    pytest.param(
        ["tt_postprocess.py:135"],
        (
            T(
                (1, 49104, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=5.3125,
                mean=0.145,
                std=1.04,
            ),
            [0, 36864, 0],
            [1, 46080, 4],
        ),
        {},
        None,
        id="tt_postprocess_135_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2
    pytest.param(
        ["tt_postprocess.py:195"],
        (
            T(
                (1, 1, 4, 9216),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            [0, 0, 0, 0],
            [1, 1, 2, 9216],
        ),
        {},
        None,
        id="tt_postprocess_195_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2
    pytest.param(
        ["tt_postprocess.py:196"],
        (
            T(
                (1, 1, 4, 9216),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            [0, 0, 2, 0],
            [1, 1, 4, 9216],
        ),
        {},
        "Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 2471936 B which is beyond max L1 size of 1572864 B",
        id="tt_postprocess_196_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:134 x2
    pytest.param(
        ["tt_postprocess.py:134"],
        (
            T(
                (1, 49104, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-3.40625,
                mean=-24.73,
                std=7.2,
            ),
            [0, 46080, 0],
            [1, 48384, 91],
        ),
        {},
        None,
        id="tt_postprocess_134_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:135 x2
    pytest.param(
        ["tt_postprocess.py:135"],
        (
            T(
                (1, 49104, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=5.3125,
                mean=0.145,
                std=1.04,
            ),
            [0, 46080, 0],
            [1, 48384, 4],
        ),
        {},
        None,
        id="tt_postprocess_135_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2
    pytest.param(
        ["tt_postprocess.py:195"],
        (
            T(
                (1, 1, 4, 2304),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            [0, 0, 0, 0],
            [1, 1, 2, 2304],
        ),
        {},
        None,
        id="tt_postprocess_195_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2
    pytest.param(
        ["tt_postprocess.py:196"],
        (
            T(
                (1, 1, 4, 2304),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            [0, 0, 2, 0],
            [1, 1, 4, 2304],
        ),
        {},
        None,
        id="tt_postprocess_196_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:134 x2
    pytest.param(
        ["tt_postprocess.py:134"],
        (
            T(
                (1, 49104, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-3.40625,
                mean=-24.73,
                std=7.2,
            ),
            [0, 48384, 0],
            [1, 48960, 91],
        ),
        {},
        None,
        id="tt_postprocess_134_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:135 x2
    pytest.param(
        ["tt_postprocess.py:135"],
        (
            T(
                (1, 49104, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=5.3125,
                mean=0.145,
                std=1.04,
            ),
            [0, 48384, 0],
            [1, 48960, 4],
        ),
        {},
        None,
        id="tt_postprocess_135_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2
    pytest.param(
        ["tt_postprocess.py:195"],
        (
            T(
                (1, 1, 4, 576),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            [0, 0, 0, 0],
            [1, 1, 2, 576],
        ),
        {},
        None,
        id="tt_postprocess_195_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2
    pytest.param(
        ["tt_postprocess.py:196"],
        (
            T(
                (1, 1, 4, 576),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            [0, 0, 2, 0],
            [1, 1, 4, 576],
        ),
        {},
        None,
        id="tt_postprocess_196_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2
    pytest.param(
        ["tt_postprocess.py:195"],
        (
            T(
                (1, 1, 4, 144),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            [0, 0, 0, 0],
            [1, 1, 2, 144],
        ),
        {},
        None,
        id="tt_postprocess_195_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2
    pytest.param(
        ["tt_postprocess.py:196"],
        (
            T(
                (1, 1, 4, 144),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            [0, 0, 2, 0],
            [1, 1, 4, 144],
        ),
        {},
        None,
        id="tt_postprocess_196_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "slice" in HOST_OPS or all(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or all its call sites are in RETINANET_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
