# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.split`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 19 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-26b-a4b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy,
qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.split"

CASES = [
    {
        "op": "ttnn.split",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16384, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 8192},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x16384x1_bf16_i-dram_f6f369",
        "kernel_key": ["ttnn.split", "split->slice*", "SliceTile(qsr_batched)|I|I"],
        "covers": {
            "models": [
                "gemma-4-26b-a4b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 18,
            "sources": [
                "models/common/sampling/tt_sampling.py:1076",
                "models/common/sampling/tt_sampling.py:1287",
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/gemma4/tt/experts/prefill.py:309",
                "models/demos/gpt_oss/tt/experts/prefill.py:172",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.split",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 32},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 3}},
        "outs": [],
        "notes": (
            "vocab 1024; k/p/temp sweep values only change runtime tensors | shrink: shapes r"
            "educed, key-preserving (outs dropped; recompute)"
        ),
        "id": "01_1x1x32x64_bf16_i-dram_216242",
        "kernel_key": ["ttnn.split", "split->slice*", "SliceTile|I|I"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:775"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_split(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
