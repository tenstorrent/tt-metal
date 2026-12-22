# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.interleaved_to_sharded`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 41 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.interleaved_to_sharded"

CASES = [
    {
        "op": "ttnn.interleaved_to_sharded",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x33x64_bf16_i-dram_fe3e41",
        "kernel_key": ["ttnn.interleaved_to_sharded", "InterleavedToSharded", "I", "HS-L1", "TILE", ""],
        "covers": {
            "models": [
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 34,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:536",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:537",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:538",
                "models/demos/gpt_oss/tests/unit/test_modules.py:878",
                "models/demos/gpt_oss/tests/unit/test_modules.py:879",
                "... +11 more",
            ],
        },
    },
    {
        "op": "ttnn.interleaved_to_sharded",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_33x64_bf16_i-dram_d7abbd",
        "kernel_key": ["ttnn.interleaved_to_sharded", "InterleavedToSharded", "I", "WS-L1", "TILE", ""],
        "covers": {
            "models": ["dit-encoders", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 7,
            "sources": ["models/tt_dit/encoders/transformer.py:1321", "models/ttt_compat/tt/model.py:1204"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_interleaved_to_sharded(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
