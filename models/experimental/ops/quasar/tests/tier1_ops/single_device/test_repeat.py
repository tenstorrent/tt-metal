# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.repeat`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 35 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-encoders, gpt-oss-120b, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v,
ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.repeat"

CASES = [
    {
        "op": "ttnn.repeat",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 2, 1, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x1x4_bf16_i-dram_eae656",
        "kernel_key": ["ttnn.repeat", "RepeatHigherDim(rm)", "ROW_MAJOR"],
        "covers": {
            "models": ["deepseek-v3", "deepseek-v3-tg", "gpt-oss-120b"],
            "merged_calls": 18,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_repeat.py:44",
                "models/demos/deepseek_v3/tt/moe_gate.py:142",
                "models/demos/deepseek_v3/tt/moe_gate.py:154",
                "models/demos/deepseek_v3/tt/moe_gate.py:173",
                "models/demos/deepseek_v3/tt/moe_gate.py:357",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.repeat",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_32x32_f32_i-dram_9922cc",
        "kernel_key": ["ttnn.repeat", "RepeatHigherDim(tile)"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
            ],
            "merged_calls": 3,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:391",
                "models/tt_dit/encoders/gemma/embeddings_connector.py:342",
            ],
        },
    },
    {
        "op": "ttnn.repeat",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 1, 2]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x1x32x1_bf16_i-dram_59f730",
        "kernel_key": ["ttnn.repeat", "RepeatLastDim", "ROW_MAJOR"],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_repeat.py:44"],
        },
    },
    {
        "op": "ttnn.repeat",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 1, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "prefill_sparsity: [1,1,ep=1,128] ones, ROW_MAJOR bf16 (from_torch default DRAM) "
            "| shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x1x1x32_bf16_i-dram_390169",
        "kernel_key": ["ttnn.repeat", "to_memory_config", "NO_DEVICE_OP_if_same_mem"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts/prefill.py:85"],
        },
    },
    {
        "op": "ttnn.repeat",
        "models": ["minimax-m3"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "score bias widened once at router build | shrink: shapes reduced, key-preserving"
            " (outs dropped; recompute)"
        ),
        "id": "04_1x32_f32_i-dram_93f4df",
        "kernel_key": ["ttnn.repeat", "untilize>RepeatHigherDim(rm)>tilize", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-encoders", "ltx-2.3-fast-i2v", "minimax-m3"],
            "merged_calls": 12,
            "sources": [
                "models/demos/deepseek_v3/tt/generator.py:1211",
                "models/demos/deepseek_v3/tt/generator.py:2886",
                "models/demos/deepseek_v3/tt/moe_gate.py:373",
                "models/demos/minimax_m3/tt/topk.py:154",
                "models/tt_dit/encoders/transformer.py:1120",
                "... +2 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_repeat(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
