# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.copy`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 38 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, glm53-flash, ideogram-4, kimi-k2.7-rmsnorm, llama3.1-8b-dp-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-
transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.copy"

CASES = [
    {
        "op": "ttnn.copy",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("write back rec_state | shrink: shapes reduced, key-preserving (outs dropped; rec" "ompute)"),
        "id": "00_1x1x64x64_f32_i-l1_2a2bc4",
        "kernel_key": ["ttnn.copy", "CopyDefaultTilized", "I", "I", "TILE", ""],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 6,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
    {
        "op": "ttnn.copy",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [33],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [33],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_33_i32_i-dram_50de50",
        "kernel_key": ["ttnn.copy", "CopySameMemoryConfig", "I", "ROW_MAJOR", ""],
        "covers": {
            "models": ["dit-encoders", "glm53-flash", "llama3.1-8b-dp-galaxy", "tt-transformers-common", "whisper"],
            "merged_calls": 8,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/kda.py:333",
                "models/common/sampling/tt_sampling.py:1063",
                "models/demos/audio/whisper/tt/whisper_generator.py:545",
                "models/tt_dit/encoders/transformer.py:1404",
            ],
        },
    },
    {
        "op": "ttnn.copy",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "conv window shift (x3) + new qkv write | shrink: shapes reduced, key-preserving "
            "(outs dropped; recompute)"
        ),
        "id": "02_1x33x64_bf16_i-dram_e3afb3",
        "kernel_key": ["ttnn.copy", "CopySameMemoryConfig", "I", "TILE", ""],
        "covers": {
            "models": ["glm53-flash", "ideogram-4", "kimi-k2.7-rmsnorm", "qwen3.6-27b", "qwen3.6-35b-a3b", "whisper"],
            "merged_calls": 24,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/kda.py:334",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:448",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:449",
                "models/demos/audio/whisper/tt/whisper_generator.py:177",
                "models/demos/audio/whisper/tt/whisper_generator.py:199",
                "... +6 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_copy(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
