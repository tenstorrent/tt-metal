# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.gt`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 20 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.gt"

CASES = [
    {
        "op": "ttnn.gt",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "Penalties1D.decode_forward; logits replicated (test from_torch w/o mapper), mask"
            "s assumed replicated [B,V] | shrink: shrunk"
        ),
        "id": "00_32x32_bf16_i-dram_e0e613",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "GT",
            "TS",
            "NONE",
            "TILE",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "-", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 17,
            "sources": [
                "models/common/sampling/tt_penalties.py:44",
                "models/common/sampling/tt_penalties.py:50",
                "tt-transformers:src/tt_transformers/modules/sampling/penalties_1d.py:321",
            ],
        },
    },
    {
        "op": "ttnn.gt",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {
            "output_tensor": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_32x32_i32_i-dram_b06536",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "GT",
            "TS",
            "NONE",
            "TILE",
            "SFPU",
            ["INT32", "INT32", "INT32"],
            ["I:DRAM", "-", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_penalties.py:381", "models/common/sampling/tt_penalties.py:413"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_gt(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
