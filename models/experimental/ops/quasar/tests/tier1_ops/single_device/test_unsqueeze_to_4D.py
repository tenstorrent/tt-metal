# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.unsqueeze_to_4D`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 79 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, ideogram-4, kimi-k3.1,
llama3.1-8b, llama3.3-70b-galaxy, minimax-m3, qwen3-32b-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.unsqueeze_to_4D"

CASES = [
    {
        "op": "ttnn.unsqueeze_to_4D",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "forward lambda wraps the embedding output (already 4D) | shrink: shapes reduced,"
            " key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x16x32_bf16_i-dram_3eb2c1",
        "kernel_key": ["ttnn.unsqueeze_to_4D", "NO_DEVICE_OP", "same_shape"],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b", "kimi-k3.1", "minimax-m3"],
            "merged_calls": 27,
            "sources": [
                "models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice.py:63",
                "models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_traced.py:174",
                "models/demos/gemma4/tt/experts/prefill.py:252",
                "models/demos/gpt_oss/tt/experts/decode.py:175",
                "models/demos/gpt_oss/tt/experts/operations.py:66",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.unsqueeze_to_4D",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x32_bf16_i-dram_dd092e",
        "kernel_key": ["ttnn.unsqueeze_to_4D", "NO_DEVICE_OP", "view"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 52,
            "sources": [
                "models/demos/deepseek_v3/tt/rope.py:291",
                "models/demos/deepseek_v3/tt/rope.py:292",
                "models/demos/gemma4/tt/model.py:1411",
                "models/demos/gemma4/tt/model.py:1833",
                "models/demos/gpt_oss/tests/unit/test_modules.py:1160",
                "... +15 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_unsqueeze_to_4D(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
