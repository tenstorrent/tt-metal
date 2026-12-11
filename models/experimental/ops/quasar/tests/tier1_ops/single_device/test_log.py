# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.log`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 6 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.log"

CASES = [
    {
        "op": "ttnn.log",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | LogProbsCalculator (old single-token path), tp_axis=1, D=8; onl"
            "y on 8/32-device meshes | LogProbsCalculator (top-K path, use_topk_logprobs), tp"
            "_axis=1, D=8; only on 8/32-device meshes | shrink: shrunk"
        ),
        "id": "00_1x1x1x32_bf16_i-dram_b0e86f",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["LOG", 0.0]],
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
            "merged_calls": 6,
            "sources": ["models/common/sampling/tt_log_probs.py:522", "models/common/sampling/tt_log_probs.py:607"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_log(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
