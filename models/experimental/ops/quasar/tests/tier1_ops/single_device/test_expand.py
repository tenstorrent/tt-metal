# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.expand`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 25 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.expand"

CASES = [
    {
        "op": "ttnn.expand",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 19, 19],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 19, 19]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 19, 19],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "00_1x1x19x19_bf16_i-dram_028e13",
        "kernel_key": ["ttnn.expand", "repeat", "to_memory_config", "NO_DEVICE_OP_if_same_mem"],
        "covers": {
            "models": ["dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/encoders/clip/model_clip.py:596"],
        },
    },
    {
        "op": "ttnn.expand",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 18],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 2, 18]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x1x1x18_bf16_i-dram_f7b7e6",
        "kernel_key": ["ttnn.expand", "repeat", "untilize>RepeatHigherDim(rm)>tilize", "TILE"],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 19,
            "sources": [
                "models/tt_dit/encoders/qwen3vl/model_qwen3vl.py:1071",
                "models/tt_dit/encoders/transformer.py:576",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_expand(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
