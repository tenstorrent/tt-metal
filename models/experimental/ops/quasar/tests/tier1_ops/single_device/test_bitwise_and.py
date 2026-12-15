# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.bitwise_and`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.bitwise_and"

CASES = [
    {
        "op": "ttnn.bitwise_and",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_2x32x32_i32_i-dram_d56fa4",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["BITWISE_AND"]],
            "INT32",
            "INT32",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_sampling.py:585"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_bitwise_and(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
