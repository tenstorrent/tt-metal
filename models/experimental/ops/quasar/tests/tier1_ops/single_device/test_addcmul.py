# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.addcmul`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 36 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3,
qwen3.6-27b, qwen3.6-35b-a3b, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.addcmul"

CASES = [
    {
        "op": "ttnn.addcmul",
        "models": ["ltx-2.3-fast-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "[video] ffn AdaLN shift + x*scale_p1 | shrink: shrunk",
        "id": "00_1x1x32x32_bf16_i-dram_092399",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "ADDCMUL",
            "TTT",
            "NONE",
            "FPU",
            ["BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v", "minimax-h3"],
            "merged_calls": 3,
            "sources": [
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:318",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:379",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:776",
            ],
        },
    },
    {
        "op": "ttnn.addcmul",
        "models": ["ltx-2.3-fast-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x32x32_f32_i-dram_3d34a7",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "ADDCMUL",
            "TTT",
            "NONE",
            "SFPU",
            ["FLOAT32"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/models/transformers/ltx/transformer_ltx.py:1060"],
        },
    },
    {
        "op": "ttnn.addcmul",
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
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "[audio] ffn AdaLN shift + x*scale_p1 | shrink: shrunk",
        "id": "02_1x1x1x32_bf16_i-dram_5a7dc8",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "ADDCMUL",
            "TTT",
            "ROW_BCAST",
            "FPU",
            ["BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 31,
            "sources": [
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                "models/tt_dit/blocks/transformer_block_opt.py:382",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:318",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:379",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:395",
                "... +7 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_addcmul(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
