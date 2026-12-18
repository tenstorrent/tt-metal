# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 25 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer"

CASES = [
    {
        "op": "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer",
        "models": ["dit-common"],
        "phase": "setup",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
            {"k": "lit", "v": [1]},
            {"k": "lit", "v": "mesh_device"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 16],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "multi-device: normalization.py:941 calls it only when cluster_size > 1; C++ retu"
            "rns None for a width-1 cluster axis (dit_fused_distributed_groupnorm.cpp:78-82);"
            " mesh_device passed as the 4th positional arg | allocation only (no kernel); inp"
            "ut C shrunk to match dit_fused_distributed_groupnorm shrink | mesh -> [1, 2] (2 "
            "ranks on cluster_axis 1)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": None, "ring_size": 2},
        "id": "00_1x1x32x32_bf16_i-dram_mesh1x2_f804ca",
        "kernel_key": ["HOST_ONLY", "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer"],
        "covers": {
            "models": ["dit-common", "flux.2-dev"],
            "merged_calls": 25,
            "sources": ["models/tt_dit/layers/normalization.py:941"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_fused_distributed_groupnorm_create_stats_buffer(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
