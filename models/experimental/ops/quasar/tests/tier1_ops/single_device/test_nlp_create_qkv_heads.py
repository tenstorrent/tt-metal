# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.nlp_create_qkv_heads`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 180 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux.2-dev, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, ideogram-4,
llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v,
ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-
transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.nlp_create_qkv_heads"

CASES = [
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 1},
            "num_kv_heads": {"k": "lit", "v": 1},
            "transpose_k_heads": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 20, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 20, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 20, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": "",
        "id": "00_1x1x32x192_bf16_i-dram_62c77b",
        "kernel_key": [
            "NlpCreateHeadsDeviceOperation::Interleaved",
            "fused",
            "untied",
            "noT",
            "noqsplit",
            "head_parallel@8x4",
            "bf",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux.2-dev",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 80,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:490",
                "models/demos/gemma4/tt/attention/operations.py:144",
                "models/demos/gpt_oss/tt/attention/operations.py:68",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/minimax_m3/tt/attention/operations.py:46",
                "... +12 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 1},
            "num_kv_heads": {"k": "lit", "v": 0},
            "transpose_k_heads": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 1024, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1x1x32x64_bf16_i-dram_e1fe09",
        "kernel_key": [
            "NlpCreateHeadsDeviceOperation::Interleaved",
            "fused",
            "untied",
            "noT",
            "noqsplit",
            "seq_parallel@8x4",
            "bf",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux.2-dev",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 81,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:490",
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/gemma4/tt/attention/operations.py:144",
                "models/demos/gpt_oss/tt/attention/operations.py:68",
                "... +16 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "num_heads": {"k": "lit", "v": 1},
            "num_kv_heads": {"k": "lit", "v": 0},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 20, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "x2 (K and V separately); [0] used; test feeds 1-token encoder states [B,1,1280]",
        "id": "02_1x1x32x64_bf16_i-dram_e9390a",
        "kernel_key": [
            "NlpCreateHeadsDeviceOperation::Interleaved",
            "fused",
            "untied",
            "transposeK",
            "noqsplit",
            "seq_parallel@8x4",
            "bf",
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 8,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:153",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:160",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:490",
            ],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 4},
            "num_kv_heads": {"k": "lit", "v": 1},
            "transpose_k_heads": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "notes": "_make_heads: q_flat + kv",
        "id": "03_1x1x32x1024_bf16_i-l1_2feedf",
        "kernel_key": [
            "NlpCreateHeadsDeviceOperation::Interleaved",
            "kv",
            "untied",
            "noT",
            "noqsplit",
            "seq_parallel@8x4",
            "bf",
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 10,
            "sources": ["models/demos/blackhole/qwen36/tt/attention/tp.py"],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 1},
            "num_kv_heads": {"k": "lit", "v": 0},
            "transpose_k_heads": {"k": "lit", "v": False},
            "runtime_rows": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 14, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "04_1x1x32x128_bf16_i-dram_82efcc",
        "kernel_key": ["NlpCreateHeadsDeviceOperation::InterleavedRuntimeRows", "fused", "untied", "noT", "noqsplit"],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:651"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_nlp_create_qkv_heads(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
