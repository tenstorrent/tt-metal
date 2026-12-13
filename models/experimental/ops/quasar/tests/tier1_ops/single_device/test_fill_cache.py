# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.fill_cache`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 30 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gpt-oss-120b, llama3.1-8b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.fill_cache"

CASES = [
    {
        "op": "ttnn.fill_cache",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": "",
        "id": "00_2x1x128x32_bf16_i-dram_3bc9e3",
        "kernel_key": ["FillCacheMultiCoreProgramFactory", "inI", "non_fp32_cache"],
        "covers": {
            "models": ["dit-encoders", "gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 25,
            "sources": [
                "models/demos/gpt_oss/tt/attention/prefill.py:183",
                "models/demos/gpt_oss/tt/attention/prefill.py:184",
                "models/tt_dit/encoders/transformer.py:1388",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:998",
            ],
        },
    },
    {
        "op": "ttnn.fill_cache",
        "models": ["tt-transformers-common"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "hand-authored: 1 head, prefill seq 64 height-sharded [32,64] on 2 cores into a ["
            "1,1,128,64] cache at batch 0; bf8 -> BF16 (fill_cache requires input dtype == ca"
            "che dtype, MX rejected) || original: sliding window prefill | shrink: no smaller"
            " config found that preserves the key; kept original (fits 8x4)"
        ),
        "id": "01_1x1x128x64_bf16_i-dram_c7e816",
        "kernel_key": ["FillCacheMultiCoreProgramFactory", "inSh", "non_fp32_cache"],
        "covers": {
            "models": ["llama3.1-8b", "tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "models/ttt_compat/tt/attention.py:1363",
                "models/ttt_compat/tt/attention.py:1368",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:998",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fill_cache(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
