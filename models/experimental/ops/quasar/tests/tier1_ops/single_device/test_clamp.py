# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.clamp`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 59 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, gpt-oss-120b, minimax-m3, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.clamp"

CASES = [
    {
        "op": "ttnn.clamp",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 56, 40],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"min": {"k": "lit", "v": -1.0}, "max": {"k": "lit", "v": 1.0}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2x1x56x40_bf16_i-dram_a3d600",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["CLAMP_TSS"]],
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
            "models": ["flux.2-dev", "gpt-oss-120b", "minimax-m3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 53,
            "sources": [
                "models/demos/gpt_oss/tt/experts/prefill.py:111",
                "models/demos/gpt_oss/tt/experts/prefill.py:145",
                "models/demos/gpt_oss/tt/experts_throughput/decode.py:77",
                "models/demos/gpt_oss/tt/experts_throughput/decode.py:81",
                "models/demos/minimax_m3/tt/moe/activation.py:86",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.clamp",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 40],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "min": {"k": "lit", "v": None},
            "max": {"k": "lit", "v": 7.0},
            "output_tensor": {
                "k": "t",
                "shape": [1, 32, 40],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        },
        "outs": [],
        "notes": " | shrink: shrunk; bfp->BFLOAT16 (op does not accept MX on Quasar)",
        "id": "01_1x32x40_bf16_i-l1_7b5920",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["CLAMP_TSS"]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:L1",
            "I:L1",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 6,
            "sources": [
                "models/demos/gpt_oss/tt/experts/operations.py:24",
                "models/demos/gpt_oss/tt/experts/operations.py:25",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_clamp(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
