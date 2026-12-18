# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.gather`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 12 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.gather"

CASES = [
    {
        "op": "ttnn.gather",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1952],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "index": {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x32x1952_bf16_i-dram_32e81b",
        "kernel_key": ["GatherSingleRowMultiCore", "TILE", "BFLOAT16", "UINT32"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 7,
            "sources": ["models/common/sampling/tt_log_probs.py:467"],
        },
    },
    {
        "op": "ttnn.gather",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": 3},
        ],
        "kwargs": {
            "index": {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        },
        "outs": [],
        "notes": ("replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh" "runk"),
        "id": "01_1x1x32x256_bf16_i-l1_7092dc",
        "kernel_key": ["GatherSingleRowSingleCore", "TILE", "BFLOAT16", "UINT16"],
        "covers": {
            "models": ["deepseek-v3", "glm53-flash"],
            "merged_calls": 3,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "models/demos/deepseek_v3/tests/unit/test_gather.py:54",
            ],
        },
    },
    {
        "op": "ttnn.gather",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "index": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "out": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_1x1x32x64_u32_i-dram_1f88e5",
        "kernel_key": ["GatherSingleRowSingleCore", "TILE", "UINT32", "UINT32"],
        "covers": {
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_log_probs.py:669"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_gather(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
