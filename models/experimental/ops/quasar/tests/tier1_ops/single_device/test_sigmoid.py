# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.sigmoid`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 85 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, glm53-flash, gpt-oss-120b, ltx-2.3,
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-m3, qwen3.6-27b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.sigmoid"

CASES = [
    {
        "op": "ttnn.sigmoid",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x1_bf16_i-dram_d3d882",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SIGMOID", 4.0, 0.0]],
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
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "gpt-oss-120b",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 51,
            "sources": [
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/blackhole/qwen36/tt/moe/shared.py",
                "models/demos/gpt_oss/tt/experts/prefill.py:113",
                "models/demos/gpt_oss/tt/experts_throughput/decode.py:88",
                "models/demos/minimax_m3/tt/moe/activation.py:91",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.sigmoid",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": "output gate | shrink: shrunk",
        "id": "01_1x1x4x32_bf16_i-dram_618d09",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SIGMOID", 4.0, 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:L1",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 18,
            "sources": ["models/demos/blackhole/qwen36/tt/attention/tp.py"],
        },
    },
    {
        "op": "ttnn.sigmoid",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": "beta | shrink: shrunk",
        "id": "02_1x1x8_bf16_i-l1_d35efb",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SIGMOID", 4.0, 0.0]],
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
            "models": ["gpt-oss-120b", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 11,
            "sources": [
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/gpt_oss/tt/experts/operations.py:29",
            ],
        },
    },
    {
        "op": "ttnn.sigmoid",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile) | shrink: shr"
            "unk"
        ),
        "id": "03_1x1x32x32_f32_i-dram_780ac0",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["SIGMOID", 4.0, 0.0]],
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
            "models": ["glm53-flash"],
            "merged_calls": 5,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:FusedRouter",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:OptimizedKDA._decay",
                "models/demos/glm53_flash/tt/moe.py:636",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sigmoid(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
