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
                low=-4.15625,
                high=5.375,
                mean=3.29e-06,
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
                low=0.007706772070378065,
                high=0.9942401647567749,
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
                low=-2.5625,
                high=2.4375,
                mean=-0.1002,
                std=0.6453,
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
                low=-4.625,
                high=4.5625,
                mean=-1.937e-06,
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
    if "unsqueeze" in HOST_OPS or any(f"unsqueeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("unsqueeze or its call site is in BEVFORMER_HOST_OPS")
    check_call("unsqueeze", device, args, kwargs, device_error)
