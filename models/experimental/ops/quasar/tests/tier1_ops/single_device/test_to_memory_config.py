# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.to_memory_config`` (single device).

20 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 463 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, llama3.1-8b,
llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v,
ltx-2.3-pro-t2v, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, resnet50, tt-transformers-common,
whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.to_memory_config"

CASES = [
    {
        "op": "ttnn.to_memory_config",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x2x64_bf16_i-dram_4c9df5",
        "kernel_key": ["ttnn.to_memory_config", "CopyDefaultRowMajor", "I", "I", "ROW_MAJOR", ""],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": [
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:152",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:70",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "distributed prefill norm stages input to DRAM | shrink: shapes reduced, key-pres"
            "erving (outs dropped; recompute)"
        ),
        "id": "01_1x1x33x64_bf16_i-l1_b671e8",
        "kernel_key": ["ttnn.to_memory_config", "CopyDefaultTilized", "I", "I", "TILE", ""],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
            ],
            "merged_calls": 102,
            "sources": [
                "models/demos/audio/whisper/tests/test_whisper_modules.py:782",
                "models/demos/audio/whisper/tests/test_whisper_modules.py:828",
                "models/demos/audio/whisper/tests/test_whisper_modules.py:837",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:136",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:145",
                "... +15 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: bl"
            "ock-float -> MXFP8_E4M3 | shrink: shard grid still uses 8 cores"
        ),
        "id": "02_1x1x64x64_mxfp8_nd-dram_304063",
        "kernel_key": ["ttnn.to_memory_config", "CopyDefaultTilized", "ND-DRAM", "I", "TILE", ""],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 3,
            "sources": ["models/demos/minimax_m3/tests/unit/test_msa_sp_cache_read_vs_ref.py:227"],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "layout": "BLOCK_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "RMSNorm short-prefill block config: seq 32 -> CoreGrid(y=1,x=7) BLOCK | shrink: "
            "shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x1x64x64_bf16_i-dram_6368ac",
        "kernel_key": ["ttnn.to_memory_config", "InterleavedToSharded", "I", "BS-L1", "TILE", ""],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "resnet50"],
            "merged_calls": 23,
            "sources": [
                "models/common/rmsnorm.py:199",
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:919"),
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["deepseek-v3-tg"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [],
        "notes": (
            "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_"
            "cores_to_corerangeset(32, 7x10)) | shrink: shapes reduced, key-preserving (outs "
            "dropped; recompute)"
        ),
        "id": "04_1x2x64_bf16_i-l1_74ec6f",
        "kernel_key": ["ttnn.to_memory_config", "InterleavedToSharded", "I", "HS-L1", "ROW_MAJOR", ""],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:143",
                "models/demos/deepseek_v3/tt/moe_gate.py:155",
                "models/demos/deepseek_v3/tt/moe_gate.py:358",
                "models/demos/deepseek_v3/tt/moe_gate.py:394",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row) | shrink: shapes reduced, key-preserving (ou"
            "ts dropped; recompute)"
        ),
        "id": "05_1x1x33x64_bf16_i-dram_9dd464",
        "kernel_key": ["ttnn.to_memory_config", "InterleavedToSharded", "I", "HS-L1", "TILE", ""],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 50,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/deepseek_v3/tt/moe_gate.py:175",
                "models/demos/deepseek_v3/tt/moe_gate.py:375",
                "models/demos/deepseek_v3/tt/moe_gate.py:410",
                "models/demos/deepseek_v3/tt/rope.py:309",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["gemma-4-12b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "GEMMA4_NORM_SHARDED_OUT: norm writes the wqkv decode activation layout (sliding)"
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "06_1x1x33x64_bf16_i-dram_643d55",
        "kernel_key": ["ttnn.to_memory_config", "InterleavedToSharded", "I", "WS-L1", "TILE", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "gemma-4-12b",
                "gemma-4-31b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 42,
            "sources": [
                "models/common/sampling/tt_sampling.py:idx",
                "models/common/sampling/tt_sampling.py:reshard",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:135",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:354",
                "models/demos/deepseek_v3/tests/unit/test_rmsnorm.py:105",
                "... +16 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 7, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": " | shrink: shapes unchanged (KEY_ERROR)",
        "id": "07_1x1x1x512_bf16_ws-l1_b8c1d1",
        "kernel_key": ["ttnn.to_memory_config", "KEY_ERROR", "TypeError"],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 10,
            "sources": [
                "models/ttt_compat/tt/attention.py:1051",
                "models/ttt_compat/tt/attention.py:1102",
                "models/ttt_compat/tt/attention.py:1170",
                "models/ttt_compat/tt/mlp.py:328",
                "models/ttt_compat/tt/mlp.py:431",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "08_1x1x33x64_bf16_i-dram_1e67bc",
        "kernel_key": ["ttnn.to_memory_config", "NO_DEVICE_OP", "same_memory_config"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 93,
            "sources": [
                "models/common/sampling/tt_sampling.py:1443",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:190",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:202",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:330",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:331",
                "... +23 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "back to the input's interleaved memory config | shrink: shapes reduced, key-pres"
            "erving (outs dropped; recompute)"
        ),
        "id": "09_1x1x64x64_bf16_bs-l1_00d178",
        "kernel_key": ["ttnn.to_memory_config", "ShardedToInterleaved", "BS-L1", "TILE", ""],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 22,
            "sources": ["models/common/rmsnorm.py:209"],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 64],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": (
            "decode tokens per device = 8; MoEGate; num_iters=1 (B<=70 cores), batch_size_per"
            "_iter=8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10) | s"
            "hrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "10_1x2x64_u16_hs-l1_45c98f",
        "kernel_key": ["ttnn.to_memory_config", "ShardedToInterleaved", "HS-L1", "ROW_MAJOR", ""],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 8,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2464",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2580",
                "models/demos/deepseek_v3/tt/moe_gate.py:354",
                "models/demos/deepseek_v3/tt/moe_gate.py:426",
                "models/demos/deepseek_v3/tt/moe_gate.py:428",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row) | shrink: shapes reduced, key-preserving (ou"
            "ts dropped; recompute)"
        ),
        "id": "11_1x1x33x64_bf16_hs-l1_ce8a5b",
        "kernel_key": ["ttnn.to_memory_config", "ShardedToInterleaved", "HS-L1", "TILE", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
            ],
            "merged_calls": 20,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_to_memory_config.py:202",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2497",
                "models/demos/deepseek_v3/tt/moe_gate.py:370",
                "models/demos/deepseek_v3/tt/moe_gate.py:388",
                "models/demos/gemma4/tt/attention/decode.py:761/771",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["gemma-4-12b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": "GEMMA4_QKV_L1_OUT -> L1 interleaved for QkvHeadsNormRope",
        "id": "12_1x1x1x2048_bf16_ws-l1_af6127",
        "kernel_key": ["ttnn.to_memory_config", "ShardedToInterleaved", "WS-L1", "TILE", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "gemma-4-12b",
                "gemma-4-31b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 31,
            "sources": [
                "models/common/sampling/tt_sampling.py:idx",
                "models/common/sampling/tt_sampling.py:reshard",
                "models/demos/blackhole/qwen36/tt/tp_common.py",
                "models/demos/deepseek_v3/tests/unit/test_to_memory_config.py:202",
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:228",
                "... +6 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "BLOCK_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "WH: create_sharded_memory_config(x.shape, CoreGrid(x=8,y=7), BLOCK) -> shard [44"
            "8,128]; input conv output block shard [416,128] (NHW 3136 over 8 rows, tile-roun"
            "ded; inferred) | shrink: shapes reduced, key-preserving (outs dropped; recompute"
            ") | shrink: block-float -> MXFP8_E4M3"
        ),
        "id": "13_1x1x64x32_mxfp8_bs-l1_7ca7ac",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardGeneric", "BS-L1", "BS-L1", "TILE"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:838"
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 1]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 1]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "hand-authored: WS-L1 TILE reshard 2 cores row -> 2 cores column, same [32,96] sh"
            "ard width keeps ReshardGeneric (no diffwidth) || original: wq_b in0 WIDTH 2x8 co"
            "res"
        ),
        "id": "14_1x1x32x192_bf16_ws-l1_84f028",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardGeneric", "WS-L1", "WS-L1", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2446"],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "WIDTH 8x8 shard [nearest_32(784)=800, 2048/64=32] | shrink: shapes reduced, key-"
            "preserving (outs dropped; recompute) | shrink: block-float -> MXFP8_E4M3"
        ),
        "id": "15_1x1x48x64_mxfp8_bs-l1_4b2f32",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardGeneric(diffwidth)", "BS-L1", "WS-L1", "TILE"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 3,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:892"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:758"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:935"),
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 40, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "BLOCK_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "qwen BH unfused qk-norm: reshard heads to BLOCK_SHARDED 2 x n_heads grid at (7,0"
            ")/(9,0) | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "16_1x1x40x64_bf16_hs-l1_870dc2",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardGeneric(diffwidth)", "HS-L1", "BS-L1", "TILE"],
        "covers": {
            "models": ["qwen3-32b-galaxy", "resnet50"],
            "merged_calls": 4,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:440",
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:763"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:903"),
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-float"
            " -> MXFP8_E4M3"
        ),
        "id": "17_1x1x33x64_mxfp8_ws-l1_54b8b9",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardGeneric(diffwidth)", "WS-L1", "WS-L1", "TILE"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "resnet50",
                "tt-transformers-common",
            ],
            "merged_calls": 20,
            "sources": [
                "models/demos/deepseek_v3/tt/decoder_block/decoder_block_2d_base.py:152",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2246",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:688",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:906",
                "models/demos/llama3_70b_galaxy/tt/lm_head.py:150",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [2, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "WH-only: create_sharded_memory_config_(x.shape, CoreGrid(x=8,y=7), HEIGHT, tile_"
            "layout=True) -> shard [896,64] | shrink: shapes reduced, key-preserving (outs dr"
            "opped; recompute)"
        ),
        "id": "18_1x1x2x64_bf16_hs-l1_a25043",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardSameWidth<L1>", "HS-L1", "HS-L1", "ROW_MAJOR"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:676"
            ],
        },
    },
    {
        "op": "ttnn.to_memory_config",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "kv_mem_cfg = get_kv_memory_config(max_local_batch_size): HEIGHT shard (32, 64) o"
            "n num_cores_to_corerangeset(max_local_batch_size, 8x8) | shrink: shapes reduced,"
            " key-preserving (outs dropped; recompute)"
        ),
        "id": "19_1x1x33x64_bf16_hs-l1_b9c54b",
        "kernel_key": ["ttnn.to_memory_config", "reshard", "ReshardSameWidth<L1>", "HS-L1", "HS-L1", "TILE"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 19,
            "sources": [
                "models/demos/gpt_oss/tt/attention/decode.py:172",
                "models/demos/gpt_oss/tt/attention/decode.py:173",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:506",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:818",
                "models/ttt_compat/tt/attention.py:778",
                "... +1 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_to_memory_config(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
