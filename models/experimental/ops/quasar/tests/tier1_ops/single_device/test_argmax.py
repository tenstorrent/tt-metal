# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.argmax`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 26 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash, llama3.1-8b, llama3.1-8b-dp-galaxy, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-
common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.argmax"

CASES = [
    {
        "op": "ttnn.argmax",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": False}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_7816a5",
        "kernel_key": ["ArgMaxMultiCoreProgramFactory", "reader_argmax_interleaved_multicore.cpp", "BFLOAT16", False],
        "covers": {
            "models": [
                "glm53-flash",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 26,
            "sources": [
                "models/common/sampling/tt_sampling.py:1058",
                "models/common/sampling/tt_sampling.py:1225",
                "models/common/sampling/tt_sampling.py:force_argmax",
                "models/common/tests/test_sampling.py:2265",
                "models/common/tests/test_sampling.py:2272",
                "... +5 more",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_argmax(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
