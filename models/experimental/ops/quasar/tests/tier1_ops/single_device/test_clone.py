# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.clone`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 60 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gpt-oss-120b, ideogram-4,
kimi-k2.7-rmsnorm, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.clone"

CASES = [
    {
        "op": "ttnn.clone",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 36],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x2x36_u16_i-dram_583405",
        "kernel_key": ["ttnn.clone", "CloneProgramFactory", "interleaved_kernels", "ROW_MAJOR", ""],
        "covers": {
            "models": ["gpt-oss-120b", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 23,
            "sources": [
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:106",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:118",
                "models/demos/gpt_oss/tt/experts_throughput/prefill.py:336",
                "models/tt_dit/models/vae/vae_wan2_1.py:1087",
                "models/tt_dit/models/vae/vae_wan2_1.py:1090",
            ],
        },
    },
    {
        "op": "ttnn.clone",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [34, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_34x64_bf16_i-dram_36f496",
        "kernel_key": ["ttnn.clone", "CloneProgramFactory", "interleaved_kernels", "TILE", ""],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gpt-oss-120b",
                "ideogram-4",
                "kimi-k2.7-rmsnorm",
            ],
            "merged_calls": 37,
            "sources": [
                "models/common/sampling/generator.py:465",
                "models/demos/deepseek_v3_d_p/tests/pcc/test_rmsnorm_fused.py:150",
                "models/tt_dit/encoders/qwen3vl/model_qwen3vl.py:360",
                "models/tt_dit/encoders/qwen3vl/vision_qwen3vl.py:554",
                "models/tt_dit/encoders/transformer.py:307",
                "... +2 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_clone(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
