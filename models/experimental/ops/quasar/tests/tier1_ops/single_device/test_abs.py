# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.abs`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 45 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.abs"

CASES = [
    {
        "op": "ttnn.abs",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2_bf16_i-dram_456501",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["ABS"]],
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
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 45,
            "sources": [
                "models/common/metrics.py:186",
                "models/common/metrics.py:189",
                "models/common/metrics.py:260",
                "models/common/metrics.py:55",
                "models/common/metrics.py:92",
                "... +3 more",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_abs(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
