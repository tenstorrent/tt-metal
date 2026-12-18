# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``clone`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_clone.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:133 x2
    pytest.param(
        ["tt_backbone.py:133"],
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
        ),
        {},
        None,
        id="tt_backbone_133",
    ),
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:139 x2
    pytest.param(
        ["tt_backbone.py:139"],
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
        ),
        {},
        None,
        id="tt_backbone_139",
    ),
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:145 x2, models/experimental/retinanet/quasar/tt/tt_fpn.py:199 x2
    pytest.param(
        ["tt_backbone.py:145", "tt_fpn.py:199"],
        (
            T(
                (1, 16, 16, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=28.0,
                mean=0.1967,
                std=1.068,
            ),
        ),
        {},
        None,
        id="tt_backbone_145",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_clone(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "clone" in HOST_OPS or all(f"clone@{site}" in HOST_OPS for site in sites):
        pytest.skip("clone or all its call sites are in RETINANET_HOST_OPS")
    check_call("clone", device, args, kwargs, device_error)
