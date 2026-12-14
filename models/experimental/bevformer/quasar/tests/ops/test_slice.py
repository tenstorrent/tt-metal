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
            [0, 0, 92800, 0],
            [1, 1, 116000, 512],
        ),
        {},
        None,
        id="tt_fpn_157_13",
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
            [0, 0, 23200, 0],
            [1, 1, 29000, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_14",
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
            [0, 0, 5800, 0],
            [1, 1, 7250, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_15",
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
            [0, 0, 116000, 0],
            [1, 1, 139200, 512],
        ),
        {},
        None,
        id="tt_fpn_157_16",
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
            [0, 0, 29000, 0],
            [1, 1, 34800, 1024],
        ),
        {},
        None,
        id="tt_fpn_157_17",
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
            [0, 0, 7250, 0],
            [1, 1, 8700, 2048],
        ),
        {},
        None,
        id="tt_fpn_157_18",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    if "slice" in HOST_OPS or any(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or its call site is in BEVFORMER_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
