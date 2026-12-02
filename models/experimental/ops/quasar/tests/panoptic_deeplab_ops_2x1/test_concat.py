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
Per-op test: ``ttnn.concat`` — every distinct call the model made, as captured.

Captured 6 call(s) to this op; 4 distinct signature(s) covering 6 of them.

Fidelity notes for this op:
  * one argument is a python list of tensors; that repr carries shape/dtype/layout but NOT memory configs, so the list elements are uploaded as DRAM interleaved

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

_OP = ttnn.concat

CASES = [
    {
        "id": "00_16x32x64_bf16_int-dram",
        "op": "ttnn.concat",
        "count": 2,
        "args": [
            {
                "k": "tlist",
                "tensors": [
                    {
                        "k": "t",
                        "shape": [1, 16, 32, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 16, 32, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 16, 32, 320],
            },
        ],
    },
    {
        "id": "01_8x16x256_bf16_int-dram",
        "op": "ttnn.concat",
        "count": 2,
        "args": [
            {
                "k": "tlist",
                "tensors": [
                    {
                        "k": "t",
                        "shape": [1, 8, 16, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 8, 16, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 8, 16, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 8, 16, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 8, 16, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 8, 16, 1280],
            },
        ],
    },
    {
        "id": "02_32x64x32_bf16_int-dram",
        "op": "ttnn.concat",
        "count": 1,
        "args": [
            {
                "k": "tlist",
                "tensors": [
                    {
                        "k": "t",
                        "shape": [1, 32, 64, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 32, 64, 128],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 160],
            },
        ],
    },
    {
        "id": "03_32x64x32_bf16_int-dram",
        "op": "ttnn.concat",
        "count": 1,
        "args": [
            {
                "k": "tlist",
                "tensors": [
                    {
                        "k": "t",
                        "shape": [1, 32, 64, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 32, 64, 256],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 288],
            },
        ],
    },
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_concat(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
