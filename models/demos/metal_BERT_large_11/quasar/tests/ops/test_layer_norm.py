# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``layer_norm`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_layer_norm.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:225 x2
    pytest.param(
        ["embeddings.py:225"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.4921875,
                high=1.0625,
                mean=1.856e-06,
                std=0.01702,
            ),
        ),
        {
            "residual_input_tensor": T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1171875,
                high=1.34375,
                mean=-0.01412,
                std=0.04782,
            ),
            "epsilon": 1e-12,
            "weight": T(
                (1, 1, 32, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0849609375,
                high=1.0,
                mean=0.8427,
                std=0.145,
            ),
            "bias": T(
                (1, 1, 32, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.81640625,
                high=0.8125,
                mean=-0.01531,
                std=0.05411,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4),
        },
        None,
        id="embeddings_225",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/bert_encoder.py:189 x2, models/demos/metal_BERT_large_11/quasar/tt/bert_encoder.py:202 x2
    pytest.param(
        ["bert_encoder.py:189", "bert_encoder.py:202"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.421875,
                high=5.4375,
                mean=-0.04122,
                std=0.5071,
            ),
        ),
        {
            "residual_input_tensor": T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.9375,
                high=24.75,
                mean=-0.003407,
                std=0.1652,
            ),
            "epsilon": 1e-12,
            "weight": T(
                (1, 1, 32, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.82421875,
                high=3.796875,
                mean=1.037,
                std=0.09592,
            ),
            "bias": T(
                (1, 1, 32, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.109375,
                high=3.890625,
                mean=-0.007411,
                std=0.2815,
            ),
            "program_config": ttnn.LayerNormDefaultProgramConfig(),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4),
        },
        None,
        id="bert_encoder_189",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_layer_norm(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "layer_norm" in HOST_OPS or all(f"layer_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("layer_norm or all its call sites are in BERT_HOST_OPS")
    check_call("layer_norm", device, args, kwargs, device_error)
