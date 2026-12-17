# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.scaled_dot_product_attention_decode`` (single device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 26 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gpt-oss-120b, llama3.1-8b, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.scaled_dot_product_attention_decode"

CASES = [
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": True},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row)"
        ),
        "id": "00_1x1x32x32_bf16_hs-l1_ddf390",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "fulltile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["dit-encoders", "llama3.1-8b", "tt-transformers-common", "whisper"],
            "merged_calls": 9,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:548",
                "models/tt_dit/encoders/transformer.py:1151",
                "models/ttt_compat/tt/attention.py:1022",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:944",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.125},
            "sliding_window_size": {"k": "lit", "v": None},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 0,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for" " paged cache tensors)"
        ),
        "id": "01_1x1x32x64_bf16_hs-l1_fd0e08",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "fulltile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.1-8b", "tt-transformers-common", "whisper"],
            "merged_calls": 4,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:548",
                "models/ttt_compat/tt/attention.py:1022",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:944",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "sliding_window_size": {"k": "lit", "v": None},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 0,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 4, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for" " paged cache tensors)"
        ),
        "id": "02_1x1x4x128_bf16_hs-l1_9cbd7d",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "halftile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:944"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "sliding_window_size": {"k": "lit", "v": None},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 0,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 16, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "11B text attention geometry == 8B | shrink: block-float -> BFLOAT16 (op rejects "
            "MX on Quasar; MXFP8_E4M3 only for paged cache tensors)"
        ),
        "id": "03_1x1x16x128_bf16_hs-l1_0ad788",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "halftile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:944"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [2, 1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 1], "orientation": "ROW_MAJOR"},
                },
            },
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "exp_approx_mode": False,
                    "q_chunk_size": 128,
                    "k_chunk_size": 128,
                    "sub_core_grids": [[0, 0, 1, 0]],
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 1 user x 8 q heads / 1 kv head, unpaged K/V seq 256 (k_chunk 128)"
            ", 2-core sub_core_grid so the user spans 2 cores (intermediate-output reduction)"
            "; cur_pos sharded on both compute cores; bf8 -> BF16 || original: test_llama_mod"
            "el quick: non-paged KV cache [32 users x 1 kv-head x 256] (per-device user slice"
            " approximate) | test_llama_model quick: non-paged KV cache [32 users x 1 kv-head"
            " x 256] (per-device user slice approximate) (Qwen3-32B dims; derived from qwen_m"
            "odel_config.py) | shrink: no smaller config found that preserves the key; kept o"
            "riginal (fits 8x4)"
        ),
        "id": "04_1x1x8x128_bf16_hs-l1_156ebc",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "nosink",
            "curposTsh",
            "ptI",
            "tileQ",
            "qSh",
            "outSh",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "halftile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:844"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sliding_window_size": {"k": "lit", "v": 64},
            "attention_sink": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.125},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 0,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sliding_window=128 on even (sliding_attention) layers, None on odd (full_attenti"
            "on) layers; attention_sink = decode_sinks [num_local_heads, 32] (sinks/scaling p"
            "added to a tile width, row-parallel); program_config get_decode_sdpa_config (8x8"
            ", q_chunk 0, k_chunk 128) | shrink: block-float -> BFLOAT16 (op rejects MX on Qu"
            "asar; MXFP8_E4M3 only for paged cache tensors)"
        ),
        "id": "05_1x1x8x64_bf16_hs-l1_16e4f6",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "unpaged",
            "nomask",
            "sink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "sliding",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "halftile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tt/attention/decode.py:230"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention_decode",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "attn_mask": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 128,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row)"
        ),
        "id": "06_1x1x32x32_bf16_hs-l1_c26f1b",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "noncausal",
            "unpaged",
            "mask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outI",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "fixedchunk",
            "fulltile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/encoders/transformer.py:1151"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_scaled_dot_product_attention_decode(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
