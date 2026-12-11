# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.reduce_scatter_minimal_direct`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.reduce_scatter_minimal_direct"

CASES = [
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_direct",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 128, 1440],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 1, 32, 1440],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "direct path: 4x90 bf8 tiles per user <= 512 KiB | shrink: bfp->MXFP8_E4M3 (MX ac"
            "ceptance of this op not verified on device); mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "id": "00_2x1x128x1440_mxfp8_i-dram_mesh1x4_738fa9",
        "kernel_key": ["ReduceScatterMinimalDirect", "ring_even", "axis1", "staging_readback", "init_sync"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/batched_prefill.py:142"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reduce_scatter_minimal_direct(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
