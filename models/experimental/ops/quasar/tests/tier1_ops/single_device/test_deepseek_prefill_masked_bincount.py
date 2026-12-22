# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.masked_bincount`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.masked_bincount"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.masked_bincount",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [128, 4],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 128},
            {"k": "lit", "v": 4},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "hand-authored: 128 tokens (multiple of the fixed 8-core row) x top-4 UINT16 TILE"
            " indices, E=128 experts, dispatch-group mask [1,128] INT32 RM | shrink: tokens=1"
            "28 (must be %8); op always uses the fixed 8-core row (0,0)-(7,0)"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op>; fixed 8-core row (0,0)-(7,0) -> needs 8 cores, not th"
            "e 2-node emulator"
        ),
        "id": "00_128x4_u16_i-dram_54b83f",
        "kernel_key": ["MaskedBincountProgramFactory"],
        "covers": {
            "models": ["gpt-oss-120b", "minimax-m3"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_moe_routing_setup.py:262"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_masked_bincount(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
