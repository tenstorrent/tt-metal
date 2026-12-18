# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``scale_mask_softmax_in_place`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_scale_mask_softmax_in_place.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/mha.py:106 x2
    pytest.param(
        ["mha.py:106"],
        (
            T(
                (7, 1, 6144, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-142.0,
                high=96.0,
                mean=-2.233,
                std=15.82,
            ),
            0.125,
            T(
                (7, 1, 32, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-99840.0, 0.0],
            ),
        ),
        {"program_config": ttnn.SoftmaxDefaultProgramConfig()},
        None,
        id="mha_106",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_scale_mask_softmax_in_place(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "scale_mask_softmax_in_place" in HOST_OPS or all(
        f"scale_mask_softmax_in_place@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("scale_mask_softmax_in_place or all its call sites are in BERT_HOST_OPS")
    check_call("scale_mask_softmax_in_place", device, args, kwargs, device_error)
