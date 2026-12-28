# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``div`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_div.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:233 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:233"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-107544.875,
                high=107544.8828125,
                mean=595.1,
                std=32160.0,
            ),
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.999999747378752e-06,
                high=70.95116424560547,
                mean=12.52,
                std=16.74,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_233",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:233 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:233"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10754488320.0,
                high=7964015104.0,
                mean=-789200000.0,
                std=2116000000.0,
            ),
            T(
                (1, 6, 1, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[928.0, 1600.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_point_sampling_3d_2d_233_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:291 x2
    pytest.param(
        ["tt_nms_free_coder.py:291"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            10,
        ),
        {"rounding_mode": "floor"},
        "ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_nms_free_coder_291",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_div(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "div" in HOST_OPS or all(f"div@{site}" in HOST_OPS for site in sites):
        pytest.skip("div or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("div", device, args, kwargs, device_error)
