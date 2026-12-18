# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.silu`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 162 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ideogram-4, ltx-2.3,
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, qwen3.6-27b, qwen3.6-35b-a3b,
wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.silu"

CASES = [
    {
        "op": "ttnn.silu",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [20],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_20_bf16_i-dram_bd0c20",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SILU"]],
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
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "z-image-turbo",
            ],
            "merged_calls": 129,
            "sources": [
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:334",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:366",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:530",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                "... +19 more",
            ],
        },
    },
    {
        "op": "ttnn.silu",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "silu(z) | shrink: shrunk",
        "id": "01_1x1x32_bf16_i-l1_a9be6c",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SILU"]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:L1",
            "I:L1",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 16,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
    {
        "op": "ttnn.silu",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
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
        "id": "02_1x1x1x32_f32_i-dram_018754",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SILU"]],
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
            "models": ["ltx-2.3", "minimax-h3", "wan-2.2-i2v", "wan-2.2-t2v", "z-image-turbo"],
            "merged_calls": 17,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:233",
                "models/tt_dit/layers/embeddings.py:105",
                "models/tt_dit/layers/embeddings.py:593",
                "models/tt_dit/layers/embeddings.py:702",
                "models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py:264",
                "... +2 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_silu(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
