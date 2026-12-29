# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.topk_large_indices`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 21 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.topk_large_indices"

CASES = [
    {
        "op": "ttnn.experimental.topk_large_indices",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 16896],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"k": {"k": "lit", "v": 512}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; sparse"
            " chunk window t=98304 (sparse_ts ladder from galaxy_defaults; t+2048 also compil"
            "ed); t_local=3072; TOPK_POOLS=512 pools -> expanded to 2048 tokens (+256 dense) "
            "by generic expand_rows | shrink: Blackhole-only op (TT_FATAL on Quasar); rows ->"
            " 2, width -> 16896 (same body)"
        ),
        "id": "00_1x1x2x16896_bf16_i-dram_3219e6",
        "kernel_key": ["TopkLargeIndices(BLACKHOLE-only: TT_FATAL on Quasar)", "Classic", "BFLOAT16"],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 4,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:select"],
        },
    },
    {
        "op": "ttnn.experimental.topk_large_indices",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 16],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"k": {"k": "lit", "v": 16}, "valid_length": {"k": "lit", "v": 8}},
        "outs": [],
        "notes": (
            "top-16 block ids (output dtype/layout assumed uint32 RM); block-cyclic cache rea"
            "d over persistent worst-case buffer | runtime scalars collapsed (lit shows first"
            " value; values seen: valid_length=[8, 16]) | shrink: Blackhole-only op (TT_FATAL"
            " on Quasar); rows -> 2, width -> 16 (same body)"
        ),
        "id": "01_1x1x2x16_bf16_i-dram_faa899",
        "kernel_key": ["TopkLargeIndices(BLACKHOLE-only: TT_FATAL on Quasar)", "FusedEndToEnd", "BFLOAT16"],
        "covers": {
            "models": ["glm53-flash", "minimax-m3"],
            "merged_calls": 17,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:select",
                "models/demos/minimax_m3/tt/attention/msa.py:198",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_topk_large_indices(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
