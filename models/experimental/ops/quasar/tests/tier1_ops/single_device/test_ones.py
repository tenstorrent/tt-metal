# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.ones`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 7 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.ones"

CASES = [
    {
        "op": "ttnn.ones",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [2, 32]}],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": " | device=mesh_device restored (dropped by extraction) | shrink: shrunk",
        "id": "00_ca1fe2",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "TILE", "I:DRAM"],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 7,
            "sources": ["models/tt_dit/encoders/transformer.py:268"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_ones(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
