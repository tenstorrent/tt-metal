# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.triu`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 12 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.triu"

CASES = [
    {
        "op": "ttnn.triu",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [19, 19],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"diagonal": {"k": "lit", "v": 1}},
        "outs": [],
        "notes": (
            " | shrink: shrunk; bfp->BFLOAT16 | bfp-only path unreachable on Quasar: key chan"
            "ges from ('COMPOSITE:host index_triu mask + multiply', 'BinaryNgDeviceOperation:"
            ":ProgramFactory', 'MUL', 'TT', 'NONE', 'TILE', 'FPU', ('BFLOAT16', 'BFLOAT16', '"
            "BFLOAT16'), ('I:DRAM', 'I:DRAM', 'I:DRAM'), 'interleaved', (), (), (), ()) to ('"
            "COMPOSITE:host index_triu mask + multiply', 'BinaryNgDeviceOperation::ProgramFac"
            "tory', 'MUL', 'TT', 'NONE', 'TILE', 'SFPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16')"
            ", ('I:DRAM', 'I:DRAM', 'I:DRAM'), 'interleaved', (), (), (), ())"
        ),
        "key_changed_by_dtype": True,
        "id": "00_19x19_bf16_i-dram_f1998a",
        "kernel_key": [
            "COMPOSITE:host index_triu mask + multiply",
            "BinaryNgDeviceOperation::ProgramFactory",
            "MUL",
            "TT",
            "NONE",
            "TILE",
            "FPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["dit-common", "dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 12,
            "sources": ["models/tt_dit/utils/tensor.py", "models/tt_dit/utils/tensor.py:1041"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_triu(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
