# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.view`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 6 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.view"

CASES = [
    {
        "op": "ttnn.view",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [8, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 8, 8]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode tokens per device = 8; MoEGate; num_iters=1 (B<=70 cores), batch_size_per"
            "_iter=8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10)"
        ),
        "id": "00_8x8_u16_i-l1_ed0fd8",
        "kernel_key": ["ttnn.view", "NO_DEVICE_OP", "view", "ROW_MAJOR"],
        "covers": {
            "models": ["deepseek-v3-tg", "qwen3-32b-galaxy"],
            "merged_calls": 5,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:445",
                "models/demos/deepseek_v3/tt/moe_gate.py:446",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:513",
            ],
        },
    },
    {
        "op": "ttnn.view",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [8, 8],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 8, 8]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 8],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); MoEGate; num_iters=1 (B<=70 cores), batch_size_per_iter="
            "8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10)"
        ),
        "id": "01_8x8_i32_i-l1_5fccbd",
        "kernel_key": ["ttnn.view", "NO_DEVICE_OP", "view", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:446"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_view(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
