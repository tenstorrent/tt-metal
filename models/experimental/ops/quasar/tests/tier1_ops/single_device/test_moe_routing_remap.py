# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.moe_routing_remap`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.moe_routing_remap"

CASES = [
    {
        "op": "ttnn.moe_routing_remap",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 4},
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "decode EP=mesh rows (4); remaps dense routing row to this row's experts; output "
            "shape assumed [1,128] | shrink: 1x1 mesh -> expert_parallel_size=1 (must equal c"
            "luster-axis extent, validate :65-70); E=32"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673)"
        ),
        "id": "00_1x32_bf16_i-dram_6a3697",
        "kernel_key": ["SingleCore"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": ["models/demos/gpt_oss/tt/experts/decode.py:61"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_moe_routing_remap(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
