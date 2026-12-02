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
Per-op test: ``ttnn.reshape`` — every distinct call the model made, as captured.

Captured 33 call(s) to this op; 11 distinct signature(s) covering 33 of them.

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

_OP = ttnn.reshape

CASES = [
    {
        "id": "00_128x256_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 10,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 8, 16, 256)},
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
        "id": "01_2048x256_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 5,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 32, 64, 256)},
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
        "id": "02_2048x32_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 5,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 32, 64, 32)},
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
        "id": "03_1x2048_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 1, 1, 2048)},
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
        "id": "04_2048x128_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2048, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 32, 64, 128)},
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
        "id": "05_512x128_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 16, 32, 128)},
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
        "id": "06_512x256_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 16, 32, 256)},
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
        "id": "07_512x64_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 2,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 16, 32, 64)},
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
        "id": "08_128x1024_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 8, 16, 1024)},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 8, 16, 1024],
            },
        ],
    },
    {
        "id": "09_128x2048_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 8, 16, 2048)},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 8, 16, 2048],
            },
        ],
    },
    {
        "id": "10_512x512_bf16_int-dram",
        "op": "ttnn.reshape",
        "count": 1,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": (1, 16, 32, 512)},
        ],
        "kwargs": {},
        "outs": [
            {
                "dtype": "BFLOAT16",
                "k": "t",
                "layout": "TILE",
                "mem": {"buffer": "DRAM", "layout": "INTERLEAVED", "shard": None},
                "shape": [1, 16, 32, 512],
            },
        ],
    },
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_reshape(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
