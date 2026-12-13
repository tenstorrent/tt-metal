# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.nlp_concat_heads_decode`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 29 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.nlp_concat_heads_decode"

CASES = [
    {
        "op": "ttnn.experimental.nlp_concat_heads_decode",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [8, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {"num_heads": {"k": "lit", "v": 2}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": " | shrink: output is WIDTH_SHARDED over num_heads cores (2); users=2 cores",
        "id": "00_1x2x8x64_bf16_hs-l1_ab7720",
        "kernel_key": ["NLPConcatHeadsDecodeProgramFactory", "bf"],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 23,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/gemma4/tt/attention/operations.py:914",
                "models/demos/gpt_oss/tt/attention/decode.py:267",
                "models/ttt_compat/tt/attention.py:1042",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:824",
            ],
        },
    },
    {
        "op": "ttnn.experimental.nlp_concat_heads_decode",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {"num_heads": {"k": "lit", "v": 2}, "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": (
            "hand-authored: 2 users on 2 cores, num_heads 2 (output WIDTH_SHARDED over num_he"
            "ads cores), explicit sub_core_grids [(0,0)-(1,0)] selects the subcoregrid factor"
            "y (CoreRangeSet encoded as [[x0,y0,x1,y1]]) | shrink: no smaller config found th"
            "at preserves the key; kept original (fits 8x4)"
        ),
        "id": "01_1x2x8x128_bf16_hs-l1_5e1c3e",
        "kernel_key": ["NLPConcatHeadsDecodeSubcoregridsProgramFactory", "bf"],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:886"],
        },
    },
    {
        "op": "ttnn.experimental.nlp_concat_heads_decode",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 2}},
            }
        ],
        "kwargs": {"num_heads": {"k": "lit", "v": 2}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 2}},
            }
        ],
        "notes": " | shrink: key not modeled for this record",
        "id": "02_1x2x2x32_bf16_hs-l1_c01b58",
        "kernel_key": ["concat_heads_decode", "UNMODELED", "KeyError"],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/encoders/transformer.py:1171"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_nlp_concat_heads_decode(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
