# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_layout`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_to_layout.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:336 x2
    pytest.param(
        ["utils.py:336"],
        (
            T(
                (1, 512, 512, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.125,
                high=2.640625,
                mean=0.2279,
                std=1.285,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_336",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x2
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 65536, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=5.851,
                std=8.452,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:336 x4
    pytest.param(
        ["utils.py:336"],
        (
            T(
                (1, 128, 128, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=16.3,
                std=12.54,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_336_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x4
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 16384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=24.375,
                mean=2.829,
                std=3.294,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x4
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 4096, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=16.125,
                mean=1.607,
                std=2.112,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:259 x2
    pytest.param(
        ["utils.py:259"],
        (
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=75.0,
                mean=2.221,
                std=4.845,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_259",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:269 x2, models/experimental/retinanet/quasar/tt/utils.py:429 x2
    pytest.param(
        ["utils.py:269", "utils.py:429"],
        (
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=66.5,
                mean=2.218,
                std=4.835,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_269",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x6
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=12.4375,
                mean=1.534,
                std=1.679,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:259 x2
    pytest.param(
        ["utils.py:259"],
        (
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=33.0,
                mean=1.026,
                std=2.134,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_259_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:269 x2
    pytest.param(
        ["utils.py:269"],
        (
            T(
                (1, 32, 32, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=32.0,
                mean=1.022,
                std=2.129,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_269_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x4
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=10.125,
                mean=0.8306,
                std=1.411,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_5",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:259 x2
    pytest.param(
        ["utils.py:259"],
        (
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=20.875,
                mean=0.6526,
                std=1.457,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_259_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:269 x2
    pytest.param(
        ["utils.py:269"],
        (
            T(
                (1, 16, 16, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=19.375,
                mean=0.652,
                std=1.454,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_269_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:413 x2
    pytest.param(
        ["utils.py:413"],
        (
            T(
                (1, 16, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="utils_413",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:429 x2
    pytest.param(
        ["utils.py:429"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="utils_429",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:413 x2
    pytest.param(
        ["utils.py:413"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=8.875,
                mean=-0.04143,
                std=2.503,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="utils_413_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x2
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-65.0,
                high=102.5,
                mean=-0.8361,
                std=13.05,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_6",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x2
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-23.0,
                high=37.5,
                mean=-0.253,
                std=6.18,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_7",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x2
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.625,
                high=19.375,
                mean=-4.728,
                std=7.128,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_8",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:370 x2
    pytest.param(
        ["utils.py:370"],
        (
            T(
                (1, 1, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.25,
                high=29.0,
                mean=-0.4282,
                std=8.204,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="utils_370_9",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_layout(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "to_layout" in HOST_OPS or all(f"to_layout@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_layout or all its call sites are in RETINANET_HOST_OPS")
    check_call("to_layout", device, args, kwargs, device_error)
