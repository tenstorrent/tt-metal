# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.slice_write`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 19 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, minimax-h3, wan-2.2-i2v, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.slice_write"

CASES = [
    {
        "op": "ttnn.experimental.slice_write",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"begins": {"k": "lit", "v": "row offset"}, "ends": {"k": "lit", "v": "row offset + L"}},
        "outs": [],
        "notes": (
            "write segment rows into the shared source table | shrink: shapes reduced, key-pr"
            "eserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x32x32_bf16_i-dram_a0d09b",
        "kernel_key": ["ttnn.experimental.slice_write", "SliceWriteRMInterleaved", "ROW_MAJOR", "ROW_MAJOR"],
        "covers": {
            "models": ["minimax-h3", "wan-2.2-i2v"],
            "merged_calls": 12,
            "sources": [
                "models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py:445",
                "models/tt_dit/pipelines/wan/pipeline_wan_i2v.py:391",
            ],
        },
    },
    {
        "op": "ttnn.experimental.slice_write",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 32, 32]},
            {"k": "lit", "v": [1, 1, 1, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "x2 per layer (inner out + outer out, both allocate_tensor_on_device DRAM bf16) |"
            " shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "01_1x1x32x32_bf16_i-dram_512602",
        "kernel_key": ["ttnn.experimental.slice_write", "to_RM>SliceWriteRMInterleaved", "TILE", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg", "whisper"],
            "merged_calls": 7,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:283",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:284",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1754",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2212",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_slice_write(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
