# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.all_to_all_dispatch`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.all_to_all_dispatch"

CASES = [
    {
        "op": "ttnn.all_to_all_dispatch",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": None, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [8, 1, 1, 7168],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [8, 1, 1, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 24, 3],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "subdevice_id": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 24, 1, 7168],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 1, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "notes": (
            "decode tokens per device = 8; MoE (non-optimized: _moe_cls -> MoE since mesh is "
            "not QUAD 16x8 and fabric FABRIC_1D); experts/device = 256/32 = 8; dispatch rows "
            "D=4; expert_mapping [1,1,256,32] uint16 RM DRAM (eye(32) repeat_interleave 8); n"
            "um_links = ccl.get_max_links(axis 0) assumed 4 | mesh normalized from [4, 8] (ax"
            "is 0) | shrink: mesh [8, 4]->[1, 3] ring 4->3; MoE shapes rescaled (experts/devi"
            "ce kept; regenerate index values < E'); per-device shapes kept (coupled op)"
        ),
        "id": "00_8x1x1x7168_bf16_i-l1_mesh1x3_824ff2",
        "kernel_key": [
            "AllToAllDispatchSparse",
            "FullPacket(assumed)",
            "1d_topology",
            "Linear",
            "line3+",
            "axis1",
            "-",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tt/moe.py:450"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_to_all_dispatch(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
