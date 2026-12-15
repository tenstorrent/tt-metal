# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.halo_scatter`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 42 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.halo_scatter"

CASES = [
    {
        "op": "ttnn.experimental.halo_scatter",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [108, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 3, 10, 10, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "np_padding_h": {"k": "lit", "v": 1},
            "np_padding_w": {"k": "lit", "v": 1},
            "border_only": {"k": "lit", "v": True},
        },
        "outs": [],
        "notes": " | shrink: shrunk (key preserved)",
        "id": "00_108x64_bf16_i-dram_3e695e",
        "kernel_key": ["HaloScatterProgramFactory", ["HaloScatterProgramFactory"], ["border_only", True]],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 42,
            "sources": ["models/tt_dit/parallel/manager.py:703", "models/tt_dit/parallel/manager.py:722"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_halo_scatter(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
