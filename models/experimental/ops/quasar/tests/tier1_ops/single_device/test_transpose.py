# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transpose`` (single device).

10 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 158 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, glm53-flash, gpt-
oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transpose"

CASES = [
    {
        "op": "ttnn.transpose",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
            {"k": "lit", "v": 1},
        ],
        "kwargs": {"pad_value": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_2x1x16x32_bf16_i-dram_ec9329",
        "kernel_key": ["ttnn.transpose", "CN", "TransposeCN", "tile", "I"],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_transpose.py:53"],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [512, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x32x1x32_bf16_hs-l1_c672d9",
        "kernel_key": ["ttnn.transpose", "HC", "TransposeHCTiledInterleaved", "alignedC", "HS-L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2304",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2548",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"pad_value": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x32x1x32_bf16_i-dram_6a5817",
        "kernel_key": ["ttnn.transpose", "HC", "TransposeHCTiledInterleaved", "alignedC", "I"],
        "covers": {
            "models": ["deepseek-v3", "deepseek-v3-tg", "qwen3.6-27b", "qwen3.6-35b-a3b", "whisper"],
            "merged_calls": 14,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:439",
                "models/demos/blackhole/qwen36/tt/attention/rope_tp.py",
                "models/demos/deepseek_v3/tests/unit/test_transpose.py:53",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2477",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x2x1x32_bf16_hs-l1_b4728e",
        "kernel_key": ["ttnn.transpose", "HC", "TransposeHCTiledInterleaved", "padC", "HS-L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 5,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2304",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2482",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2539",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_1x1x1x32_bf16_i-dram_95f5db",
        "kernel_key": ["ttnn.transpose", "HC", "TransposeHCTiledInterleaved", "padC", "I"],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 85,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:435",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:439",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:529",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:531",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:533",
                "... +20 more",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": -2},
            {"k": "lit", "v": -1},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | vocab"
            " 1024; k/p/temp sweep values only change runtime tensors | trace capture/replay "
            "(topk mode); trace ops not recorded"
        ),
        "id": "05_1x1x1x32_bf16_i-dram_70a72f",
        "kernel_key": ["ttnn.transpose", "WH", "TransposeWH", "TILE", "I"],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "gpt-oss-120b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 29,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/common/tests/test_validation_tools.py:192",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:859",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:222",
                "models/tt_dit/encoders/clip/model_clip.py:179",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2, 32, 8],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 3},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "rank-6 sparse_matmul output [1,G,1,E,32,I] | shrink: shapes reduced, key-preserv"
            "ing (outs dropped; recompute) | shrink: block-float -> MXFP8_E4M3"
        ),
        "id": "06_1x1x1x2x32x8_mxfp8_i-dram_406bd2",
        "kernel_key": ["ttnn.transpose", "permute", "PermuteMultiCoreTileInvariant", "TILE", "rank>4"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 10,
            "sources": [
                "models/demos/gpt_oss/tt/experts/prefill.py:104",
                "models/demos/gpt_oss/tt/experts/prefill.py:137",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 1, 4],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
            {"k": "lit", "v": 3},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_2x1x1x4_bf16_i-dram_1e16f3",
        "kernel_key": ["ttnn.transpose", "permute", "PermuteMultiCoreTileRowInvariant", "TILE", "I"],
        "covers": {
            "models": ["gpt-oss-120b", "whisper"],
            "merged_calls": 5,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:528",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:530",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:532",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:561",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:220",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 1, 8],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: bl" "ock-float -> MXFP8_E4M3"
        ),
        "id": "08_1x32x1x8_mxfp8_i-l1_702fed",
        "kernel_key": ["ttnn.transpose", "typecast>HC>typecast", "TransposeHCTiledInterleaved", "alignedC", "I"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": [
                "models/demos/gpt_oss/tt/experts/decode.py:121",
                "models/demos/gpt_oss/tt/experts/decode.py:94",
            ],
        },
    },
    {
        "op": "ttnn.transpose",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 8],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: bl" "ock-float -> MXFP8_E4M3"
        ),
        "id": "09_1x32x8_mxfp8_i-l1_a3d69c",
        "kernel_key": ["ttnn.transpose", "typecast>HC>typecast", "TransposeHCTiledInterleaved", "padC", "I"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": ["models/demos/gpt_oss/tt/experts/decode.py:128"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_transpose(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
