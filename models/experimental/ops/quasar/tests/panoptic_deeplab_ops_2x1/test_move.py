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
Per-op test: ``ttnn.move`` — every distinct call the model made, as captured.

Captured 20 call(s) to this op; 1 distinct signature(s) covering 20 of them.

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

_OP = ttnn.move

CASES = [
    {
        "id": "00_128x256_bf16_bs-l1",
        "op": "ttnn.move",
        "count": 20,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [128, 128], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {
                    "buffer": "L1",
                    "layout": "BLOCK_SHARDED",
                    "shard": {"grid": [[0, 0, 1, 0]], "orientation": "ROW_MAJOR", "shape": [128, 128]},
                },
                "shape": [1, 1, 128, 256],
            },
        ],
    },
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_move(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
