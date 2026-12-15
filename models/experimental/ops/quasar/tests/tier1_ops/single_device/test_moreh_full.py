# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.moreh_full`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.moreh_full"

CASES = [
    {
        "op": "ttnn.moreh_full",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "shape": {"k": "lit", "v": [2, 32, 32]},
            "fill_value": {"k": "lit", "v": 0},
            "layout": {"k": "layout", "v": "ROW_MAJOR"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "device=mesh_device kwarg omitted | device=mesh_device restored (dropped by extra" "ction) | shrink: shrunk"
        ),
        "id": "00_7e8363",
        "kernel_key": ["FullInterleavedProgramFactory", "BFLOAT16", "ROW_MAJOR", "I:DRAM"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:122"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_moreh_full(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
