# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sigmoid`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_sigmoid.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:188 x2
    pytest.param(
        ["tt_decoder.py:188"],
        (
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.857919216156006,
                high=5.151061534881592,
                mean=0.02289,
                std=1.398,
            ),
        ),
        {},
        None,
        id="tt_decoder_188",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:289 x2
    pytest.param(
        ["tt_nms_free_coder.py:289"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7470703125,
                high=1.2880859375,
                mean=0.8634,
                std=0.1004,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_289",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sigmoid(device, sites, args, kwargs, device_error):
    if "sigmoid" in HOST_OPS or any(f"sigmoid@{site}" in HOST_OPS for site in sites):
        pytest.skip("sigmoid or its call site is in BEVFORMER_HOST_OPS")
    check_call("sigmoid", device, args, kwargs, device_error)
