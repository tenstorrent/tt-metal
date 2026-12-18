# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.chunk`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 17 statically extracted call(s) made by the tier-1 model tests of:
ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.chunk"

CASES = [
    {
        "op": "ttnn.chunk",
        "models": ["ltx-2.3-fast-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [9, 1, 2, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
        "outs": [
            {
                "k": "t",
                "shape": [9, 1, 1, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [9, 1, 1, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": "",
        "id": "00_9x1x2x1024_bf16_i-dram_c72f96",
        "kernel_key": [
            "ttnn.chunk",
            "chunk->slice*",
            "SliceTile(qsr_batched)|I|I",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreInterleaved|I|I|bf16acc]>"
                "SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreDefault|I|I|bf16ac"
                "c]"
            ),
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/ltx/transformer_ltx.py:910"],
        },
    },
    {
        "op": "ttnn.chunk",
        "models": ["ltx-2.3-fast-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 4096],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 4096],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 4096],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": "",
        "id": "01_1x1x2x4096_bf16_i-dram_be700e",
        "kernel_key": [
            "ttnn.chunk",
            "chunk->slice*",
            "SliceTile|I|I",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreBlockInterleaved|I|I|bf16"
                "acc]>SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreBlockInterlea"
                "ved|I|I|bf16acc]"
            ),
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/ltx/transformer_ltx.py:920"],
        },
    },
    {
        "op": "ttnn.chunk",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 1280],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
            {"k": "lit", "v": -2},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1280],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 1280],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": "",
        "id": "02_1x1x2x1280_f32_i-dram_2916e6",
        "kernel_key": [
            "ttnn.chunk",
            "chunk->slice*",
            "SliceTile|I|I",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreBlockInterleaved|I|I|fp32"
                "acc]>SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreBlockInterlea"
                "ved|I|I|fp32acc]"
            ),
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 8,
            "sources": [
                "models/tt_dit/models/transformers/wan2_2/transformer_wan.py:189",
                "models/tt_dit/models/transformers/wan2_2/transformer_wan.py:640",
            ],
        },
    },
    {
        "op": "ttnn.chunk",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x1x2x64_bf16_i-dram_2bf7ff",
        "kernel_key": [
            "ttnn.chunk",
            "chunk->slice*",
            "SliceTile|I|I",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreInterleaved|I|I|bf16acc]>"
                "SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreDefault|I|I|bf16ac"
                "c]"
            ),
        ],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 2,
            "sources": [
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:1046",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:1056",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:1082",
            ],
        },
    },
    {
        "op": "ttnn.chunk",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_2x1x1x64_bf16_i-dram_452b54",
        "kernel_key": ["ttnn.chunk", "chunk->slice*", "SliceTile|I|I"],
        "covers": {
            "models": [
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
            ],
            "merged_calls": 5,
            "sources": [
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:426",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:450",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:472",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:475",
                "models/tt_dit/models/transformers/transformer_ideogram4.py:499",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_chunk(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
