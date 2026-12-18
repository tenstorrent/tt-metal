# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.maximum`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.maximum"

CASES = [
    {
        "op": "ttnn.maximum",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; indexe"
            "r keys on gathered rows (32 idx heads x 128; kpool 4; ape fp32 [1,1,1,128]); x3 "
            "| shrink: shrunk"
        ),
        "id": "00_1x1x32x32_f32_i-dram_af51cf",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "MAXIMUM",
            "TT",
            "NONE",
            "TILE",
            "SFPU",
            ["FLOAT32", "FLOAT32", "FLOAT32"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled"],
        },
    },
    {
        "op": "ttnn.maximum",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x1x32_f32_i-dram_0e56c0",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["MAXIMUM"]],
            "FLOAT32",
            "FLOAT32",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 7,
            "sources": ["models/demos/minimax_m3/tt/parallel_embedding.py:221"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_maximum(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
