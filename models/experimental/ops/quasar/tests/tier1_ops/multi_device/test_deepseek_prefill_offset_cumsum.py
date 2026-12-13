# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.offset_cumsum`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.offset_cumsum"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.offset_cumsum",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": 4, "dim": None, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "experts_per_chip": {"k": "lit", "v": 4},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "use_l1_small_for_semaphores": {"k": "lit", "v": False},
        },
        "outs": [],
        "notes": (
            "hand-authored: histogram = masked_bincount output [E=128] UINT32 RM DRAM; expert"
            "s_per_chip 4, all_gather along the 4-device ring axis kept || original: internal"
            " all-gather over the dispatch (SP) axis | shrink: histogram = masked_bincount ou"
            "tput [E] UINT32 RM (generate; E kept); mesh along cluster_axis reduced to the sm"
            "allest ring size with the same all_gather sub-key"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op> for the device op; its composite all_gather is a CCL -"
            "> multi-device not runnable on Quasar"
        ),
        "id": "00_128_u32_i-dram_mesh1x4_3b1018",
        "kernel_key": [
            "composite:all_gather+to_layout+OffsetCumsumProgramFactory",
            ["AllGatherMulticastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "minimax-m3"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_moe_routing_setup.py:271"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_offset_cumsum(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
