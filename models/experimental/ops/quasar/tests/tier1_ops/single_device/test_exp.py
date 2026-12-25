# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.exp`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.exp"

CASES = [
    {
        "op": "ttnn.exp",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x32x32_bf16_i-dram_d94910",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["EXP", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 7,
            "sources": ["models/common/sampling/tt_log_probs.py:402"],
        },
    },
    {
        "op": "ttnn.exp",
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
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; indexe"
            "r keys on gathered rows (32 idx heads x 128; kpool 4; ape fp32 [1,1,1,128]); x4 "
            "| shrink: shrunk"
        ),
        "id": "01_1x1x32x32_f32_i-dram_98ed4a",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["EXP", 0.0]],
            "FLOAT32",
            "FLOAT32",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_exp(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
