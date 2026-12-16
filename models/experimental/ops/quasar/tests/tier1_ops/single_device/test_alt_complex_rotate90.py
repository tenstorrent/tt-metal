# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.alt_complex_rotate90`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 4 statically extracted call(s) made by the tier-1 model tests of:
flux-multihost-tests, flux.1-dev, flux.1-schnell.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.alt_complex_rotate90"

CASES = [
    {
        "op": "ttnn.alt_complex_rotate90",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2x32x32_bf16_i-dram_b66d15",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["ALT_COMPLEX_ROTATE90"]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/blocks/attention.py:375"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_alt_complex_rotate90(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
