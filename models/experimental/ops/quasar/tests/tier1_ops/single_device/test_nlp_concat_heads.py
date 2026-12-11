# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.nlp_concat_heads`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 95 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.nlp_concat_heads"

CASES = [
    {
        "op": "ttnn.experimental.nlp_concat_heads",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1280],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "test feeds 1-token encoder states [B,1,1280]",
        "id": "00_1x2x32x64_bf16_i-dram_f05a12",
        "kernel_key": ["NLPConcatHeadsProgramFactory", "inI", "outI"],
        "covers": {
            "models": [
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 95,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:576",
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/blackhole/qwen36/tt/vision/",
                "... +6 more",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_nlp_concat_heads(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
