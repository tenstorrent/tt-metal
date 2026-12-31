# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.unsqueeze`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 254 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gpt-
oss-120b, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3,
minimax-m3, wan-2.2-i2v, wan-2.2-t2v, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.unsqueeze"

CASES = [
    {
        "op": "ttnn.unsqueeze",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 3],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x32x3_bf16_i-dram_ab9be6",
        "kernel_key": ["ttnn.unsqueeze", "NO_DEVICE_OP", "view"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gpt-oss-120b",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
            ],
            "merged_calls": 176,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:43",
                "models/demos/deepseek_v3/tt/embedding/embedding1d.py:216",
                "models/demos/deepseek_v3/tt/moe_gate.py:356",
                "models/demos/deepseek_v3/tt/moe_gate.py:372",
                "models/demos/deepseek_v3/tt/moe_gate.py:390",
                "... +32 more",
            ],
        },
    },
    {
        "op": "ttnn.unsqueeze",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x1x32x4_bf16_i-dram_6b0d52",
        "kernel_key": ["ttnn.unsqueeze", "ReshapeViewRM", "src_unal", "", "1kernel"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/prefill.py:463"],
        },
    },
    {
        "op": "ttnn.unsqueeze",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 9],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 9, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "02_1x9_f32_i-dram_ad5059",
        "kernel_key": ["ttnn.unsqueeze", "ReshapeViewTiled", "I", "I"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
            ],
            "merged_calls": 77,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:168",
                "models/tt_dit/blocks/rope.py",
                "models/tt_dit/blocks/rope.py:70",
                "models/tt_dit/encoders/clip/model_clip.py:589",
                "models/tt_dit/encoders/gemma/embeddings_connector.py:215",
                "... +2 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_unsqueeze(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
