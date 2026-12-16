# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.sampling`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 16 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.sampling"

CASES = [
    {
        "op": "ttnn.sampling",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "k": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "p": {
                "k": "t",
                "shape": [1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "temp": {
                "k": "t",
                "shape": [1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sub_core_grids": {"k": "lit", "v": None},
            "output_tensor": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | outpu"
            "t token tensor shape inferred | vocab 1024; k/p/temp sweep values only change ru"
            "ntime tensors | output token tensor shape inferred | trace capture/replay (topk "
            "mode); trace ops not recorded | output token tensor shape inferred | shrink: shr"
            "unk"
        ),
        "id": "00_1x1x1x32_bf16_i-dram_543be4",
        "kernel_key": ["SamplingProgramFactory", "BFLOAT16", "INT32", False],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:652",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1267",
            ],
        },
    },
    {
        "op": "ttnn.sampling",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "k": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "p": {
                "k": "t",
                "shape": [1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "temp": {
                "k": "t",
                "shape": [1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sub_core_grids": {"k": "lit", "v": None},
            "output_tensor": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": "output shape [1,1,1,32] uint32 RM inferred | shrink: shrunk",
        "id": "01_1x1x1x32_bf16_i-dram_997beb",
        "kernel_key": ["SamplingProgramFactory", "BFLOAT16", "UINT32", False],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 8,
            "sources": ["models/common/sampling/tt_sampling.py:1470"],
        },
    },
    {
        "op": "ttnn.sampling",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "k": {
                "k": "t",
                "shape": [32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "p": {
                "k": "t",
                "shape": [32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "temp": {
                "k": "t",
                "shape": [32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
            "output_tensor": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": "output shape [1,1,1,32] uint32 RM inferred | shrink: shrunk",
        "id": "02_1x1x32x64_bf16_i-dram_49f12c",
        "kernel_key": ["SamplingProgramFactory", "BFLOAT16", "UINT32", True],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_sampling.py:1470", "models/common/sampling/tt_sampling.py:sampling"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sampling(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
