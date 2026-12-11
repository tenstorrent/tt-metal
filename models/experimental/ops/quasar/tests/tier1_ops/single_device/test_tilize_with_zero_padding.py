# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.tilize_with_zero_padding`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gpt-oss-120b, ltx-2.3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.tilize_with_zero_padding"

CASES = [
    {
        "op": "ttnn.tilize_with_zero_padding",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 1056],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x8x1056_bf16_i-l1_2d3a0d",
        "kernel_key": [
            "ttnn.tilize_with_zero_padding",
            "TilizeWithValPaddingMultiCoreBlockInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2583"],
        },
    },
    {
        "op": "ttnn.tilize_with_zero_padding",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x32_bf16_i-dram_38543d",
        "kernel_key": [
            "ttnn.tilize_with_zero_padding",
            "TilizeWithValPaddingMultiCoreDefault",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "gpt-oss-120b", "ltx-2.3"],
            "merged_calls": 7,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2465",
                "models/demos/gpt_oss/tt/experts/decode.py:67",
                "models/tt_dit/layers/normalization.py:1066",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_tilize_with_zero_padding(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
