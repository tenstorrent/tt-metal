# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``unsqueeze`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_unsqueeze.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:181 x2
    pytest.param(
        ["tt_decoder.py:181"],
        (
            T(
                (1, 900, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9877384901046753,
                mean=0.4968,
                std=0.2613,
            ),
            2,
        ),
        {},
        None,
        id="tt_decoder_181",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:66 x2
    pytest.param(
        ["tt_common.py:66"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=5.375,
                mean=1.617e-07,
                std=0.9999,
            ),
            0,
        ),
        {},
        None,
        id="tt_common_66",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:66 x2
    pytest.param(
        ["tt_common.py:66"],
        (
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007704322692006826,
                high=0.9942394495010376,
                mean=0.5036,
                std=0.2612,
            ),
            0,
        ),
        {},
        None,
        id="tt_common_66_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:66 x4
    pytest.param(
        ["tt_common.py:66"],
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
            0,
        ),
        {},
        None,
        id="tt_common_66_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:211 x2
    pytest.param(
        ["tt_perception_transformer.py:211"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=4.5625,
                mean=-2.295e-06,
                std=0.9798,
            ),
            1,
        ),
        {},
        None,
        id="tt_perception_transformer_211",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_unsqueeze(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "unsqueeze" in HOST_OPS or all(f"unsqueeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("unsqueeze or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("unsqueeze", device, args, kwargs, device_error)
