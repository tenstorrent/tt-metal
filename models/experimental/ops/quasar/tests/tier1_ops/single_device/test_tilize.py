# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.tilize`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.tilize"

CASES = [
    {
        "op": "ttnn.tilize",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1056],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape; skip_with_l"
            "lk_assert inactive (LLK asserts not enabled in this CI env) | shrink: shapes red"
            "uced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x32x1056_bf16_i-l1_d5abe3",
        "kernel_key": ["ttnn.tilize", "TilizeMultiCoreBlock", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_tilize.py:43"],
        },
    },
    {
        "op": "ttnn.tilize",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 1056],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_32x1056_i32_i-dram_5fa456",
        "kernel_key": ["ttnn.tilize", "TilizeMultiCoreBlock", "I", "I", "fp32acc", "int32"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 5,
            "sources": ["models/common/sampling/tt_penalties.py:396"],
        },
    },
    {
        "op": "ttnn.tilize",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape; skip_with_l"
            "lk_assert inactive (LLK asserts not enabled in this CI env) | shrink: shapes red"
            "uced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x1x64x32_bf16_i-dram_932f3a",
        "kernel_key": ["ttnn.tilize", "TilizeMultiCoreDefault", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_tilize.py:43"],
        },
    },
    {
        "op": "ttnn.tilize",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape; skip_with_l"
            "lk_assert inactive (LLK asserts not enabled in this CI env) | shrink: shapes red"
            "uced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x1x64x32_f32_i-dram_88a933",
        "kernel_key": ["ttnn.tilize", "TilizeMultiCoreDefault", "I", "I", "fp32acc", ""],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_tilize.py:43"],
        },
    },
    {
        "op": "ttnn.tilize",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}, "use_low_perf": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_64x32_i32_i-dram_4383cd",
        "kernel_key": ["ttnn.tilize", "TilizeSingleCore", "I", "I", "fp32acc", "int32"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_penalties.py:365"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_tilize(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
