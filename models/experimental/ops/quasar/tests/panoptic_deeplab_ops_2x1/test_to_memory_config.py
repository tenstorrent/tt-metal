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
Per-op test: ``ttnn.to_memory_config`` — every distinct call the model made, as captured.

Captured 59 call(s) to this op; 21 distinct signature(s) covering 59 of them.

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

_OP = ttnn.to_memory_config

CASES = [
    {
        "id": "00_8x16x256_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 14,
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 16, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 8, 16, 256],
            },
        ],
    },
    {
        "id": "01_128x256_bf16_bs-l1",
        "op": "ttnn.to_memory_config",
        "count": 6,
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
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 128, 256],
            },
        ],
    },
    {
        "id": "02_16x32x256_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 4,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 16, 32, 256],
            },
        ],
    },
    {
        "id": "03_128x512_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 3,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 128, 512],
            },
        ],
    },
    {
        "id": "04_2048x64_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 3,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 2048, 64],
            },
        ],
    },
    {
        "id": "05_32x64x128_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 3,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 128],
            },
        ],
    },
    {
        "id": "06_32x64x256_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 3,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 256],
            },
        ],
    },
    {
        "id": "07_32x64x32_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 3,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "L1", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 32],
            },
        ],
    },
    {
        "id": "08_1x2048_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "ROW_MAJOR",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 1, 2048],
            },
        ],
    },
    {
        "id": "09_1x256_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 1, 256],
            },
        ],
    },
    {
        "id": "10_2048x32_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 2048, 32],
            },
        ],
    },
    {
        "id": "11_512x512_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 512, 512],
            },
        ],
    },
    {
        "id": "12_16x32x128_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 16, 32, 128],
            },
        ],
    },
    {
        "id": "13_16x32x64_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 16, 32, 64],
            },
        ],
    },
    {
        "id": "14_32x64x32_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 32, 64, 32],
            },
        ],
    },
    {
        "id": "15_128x1024_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 128, 1024],
            },
        ],
    },
    {
        "id": "16_128x2048_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 128, 2048],
            },
        ],
    },
    {
        "id": "17_2048x256_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 2048, 256],
            },
        ],
    },
    {
        "id": "18_512x128_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 512, 128],
            },
        ],
    },
    {
        "id": "19_512x512_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 512, 512],
            },
        ],
    },
    {
        "id": "20_8192x64_bf16_int-dram",
        "op": "ttnn.to_memory_config",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8192, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 1, 8192, 64],
            },
        ],
    },
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_to_memory_config(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
