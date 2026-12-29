# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.cos`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 55 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.cos"

CASES = [
    {
        "op": "ttnn.cos",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_c84b9c",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["COS"]],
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
            "models": [
                "dit-common",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
            ],
            "merged_calls": 6,
            "sources": ["models/tt_dit/layers/embeddings.py:63"],
        },
    },
    {
        "op": "ttnn.cos",
        "models": ["flux.1-schnell", "flux.1-dev", "flux.2-dev", "wan-2.2-t2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x1x32_f32_i-dram_fdce87",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["COS"]],
            "FLOAT32",
            "FLOAT32",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ltx-2.3",
                "minimax-h3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 49,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:502",
                "models/tt_dit/blocks/rope.py",
                "models/tt_dit/blocks/rope.py:74",
                "models/tt_dit/layers/embeddings.py:227",
                "models/tt_dit/layers/embeddings.py:63",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_cos(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
