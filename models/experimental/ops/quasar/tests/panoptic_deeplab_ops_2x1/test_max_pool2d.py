# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python models/experimental/llama32_1b_quasar/tests/graph_ops/generate_from_graph_capture.py \
#       --capture generated/ttnn/reports/pdl_qsr_2x1_128x256_nov30_2035/graph_capture.python_io.json --out models/experimental/ops/quasar/tests/panoptic_deeplab_ops_2x1 --max-cases 64
# Source capture: generated/ttnn/reports/pdl_qsr_2x1_128x256_nov30_2035/graph_capture.python_io.json
# ---------------------------------------------------------------------------
"""
Per-op test: ``ttnn.max_pool2d`` — every distinct call the model made, as captured.

Captured 1 call(s) to this op; 1 distinct signature(s) covering 1 of them.

Each CASES entry is one distinct call: the exact input shapes / dtypes / layouts /
memory configs, the keyword arguments (memory_config, program_config, scalars) and
one captured output spec per tensor the op returned. ``count`` is how many times
that exact call occurred in the captured run. See ``graph_case.py`` for how a case
is materialized and checked, and README.md for the fidelity caveats (random inputs,
no compute_kernel_config).
"""

import pytest

import ttnn
from models.experimental.ops.quasar.tests.panoptic_deeplab_ops import graph_case as G

_OP = ttnn.max_pool2d

CASES = [
    {
        "id": "00_8192x128_bf16_int-dram",
        "op": "ttnn.max_pool2d",
        "count": 1,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 8192, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "channels": {"k": "lit", "v": 128},
            "batch_size": {"k": "lit", "v": 1},
            "input_h": {"k": "lit", "v": 64},
            "input_w": {"k": "lit", "v": 128},
            "kernel_size": {"k": "lit", "v": (3, 3)},
            "stride": {"k": "lit", "v": (2, 2)},
            "padding": {"k": "lit", "v": (1, 1)},
            "dilation": {"k": "lit", "v": (1, 1)},
            "ceil_mode": {"k": "lit", "v": False},
            "deallocate_input": {"k": "lit", "v": False},
            "reallocate_halo_output": {"k": "lit", "v": True},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "output_layout": {"k": "layout", "v": "TILE"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {
                    "buffer": "L1",
                    "layout": "WIDTH_SHARDED",
                    "shard": {"grid": [[0, 0, 1, 0]], "orientation": "ROW_MAJOR", "shape": [2048, 64]},
                },
                "shape": [1, 1, 2048, 128],
            },
        ],
    },
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_max_pool2d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
