# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.paged_scaled_dot_product_attention_decode`` (single device).

11 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 35 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy,
qwen3-32b-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.paged_scaled_dot_product_attention_decode"

CASES = [
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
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
                "shape": [4, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
                    "k_chunk_size": 0,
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
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "WH gate synthetic 8B geometry (dim4096, 32/8/128); max_batch 1; paged max_blocks"
            " 32 | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only "
            "for paged cache tensors)"
        ),
        "id": "00_1x1x32x128_bf16_hs-l1_13bf91",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "dynchunk",
            "fulltile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "models/ttt_compat/tt/attention.py:1009",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:928",
            ],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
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
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
                    "k_chunk_size": 0,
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
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for pa"
            "ged cache tensors)"
        ),
        "id": "01_1x1x32x64_bf16_hs-l1_3d59a6",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "dynchunk",
            "fulltile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.1-8b", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/ttt_compat/tt/attention.py:1009",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:928",
            ],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 64],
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
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 0,
                    "k_chunk_size": 0,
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
                "shape": [1, 32, 4, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for pa"
            "ged cache tensors)"
        ),
        "id": "02_1x1x4x64_bf16_hs-l1_944c49",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "dynchunk",
            "halftile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/ttt_compat/tt/attention.py:1009",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:928",
            ],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 64],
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
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
                    "k_chunk_size": 0,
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
                "shape": [1, 32, 16, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for pa"
            "ged cache tensors)"
        ),
        "id": "03_1x1x16x64_bf16_hs-l1_f64da1",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "dynchunk",
            "halftile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:928"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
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
                "shape": [4, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 64],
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
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.125},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                    "exp_approx_mode": None,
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
                "shape": [1, 32, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for" " paged cache tensors)"
        ),
        "id": "04_1x1x32x64_bf16_hs-l1_bfb3ad",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "exp_approx",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": [
                "models/demos/gpt_oss/tests/unit/test_rope.py:1657",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1702",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1988",
            ],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 512],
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
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 1.0},
            "sliding_window_size": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 64,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "paged_cache_geometry": {
                "k": "cfg",
                "kind": "PagedCacheGeometryOverride",
                "fields": {"block_size": 64, "num_kv_heads": 1},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 4, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "global; global (hd 512, B=1, bf16 cache) uses the (8,4) grid; q stays height-sha"
            "rded from the fused head op"
        ),
        "id": "05_1x1x4x512_bf16_hs-l1_31b0cf",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 2,
            "sources": ["models/demos/gemma4/tt/attention/decode.py:1075"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 256],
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
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 1.0},
            "sliding_window_size": {"k": "lit", "v": 64},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 64,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                    "max_cores_per_head_batch": 2,
                },
            },
            "paged_cache_geometry": {
                "k": "cfg",
                "kind": "PagedCacheGeometryOverride",
                "fields": {"block_size": 64, "num_kv_heads": 1},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 4, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sliding; global (hd 512, B=1, bf16 cache) uses the (8,4) grid; q stays height-sh"
            "arded from the fused head op"
        ),
        "id": "06_1x1x4x256_bf16_hs-l1_3ff8d4",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
            "nomask",
            "nosink",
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
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 2,
            "sources": ["models/demos/gemma4/tt/attention/decode.py:1075"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [8, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [8, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table_tensor": {
                "k": "t",
                "shape": [2, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "exp_approx_mode": False,
                    "q_chunk_size": 0,
                    "k_chunk_size": 0,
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
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 2 users x 8 q heads / 1 kv head on a 2-core sub_core_grid (1 core"
            " per user), DRAM cur_pos [2] + page table [2,4], paged K/V 8 blocks of 64, dynam"
            "ic k chunk; bf8 -> BF16 || original: demo paged KV (block 64, 2048 blocks); toke"
            "n-matching run is untraced with DRAM cur_pos/page_table (ci-eval-1 traced may sh"
            "ard them) | demo paged KV (block 64, 2048 blocks); token-matching run is untrace"
            "d with DRAM cur_pos/page_table (ci-eval-1 traced may shard them) (Qwen3-32B dims"
            "; derived from qwen_model_config.py) | shrink: no smaller config found that pres"
            "erves the key; kept original (fits 8x4)"
        ),
        "id": "07_1x2x8x128_bf16_hs-l1_137f48",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outSh",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "dynchunk",
            "halftile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:833"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [16, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [16, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [2, 2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 2], "orientation": "ROW_MAJOR"},
                },
            },
            "page_table_tensor": {
                "k": "t",
                "shape": [4, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [2, 8], "orientation": "ROW_MAJOR"},
                },
            },
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "exp_approx_mode": False,
                    "q_chunk_size": 0,
                    "k_chunk_size": 0,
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
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 2 users x 8 q heads / 1 kv head on a 2-core sub_core_grid (1 core"
            " per user -> no intermediate output); cur_pos [1,B] and page table [B,8 blocks] "
            "replicated per compute core (sharded, aliased into CBs); paged K/V 16 blocks of "
            "64; bf8 -> BF16 || original: unit test paged (block 64, 4096 blocks), sharded cu"
            "r_pos/page_table | unit test paged (block 64, 4096 blocks), sharded cur_pos/page"
            "_table (Qwen3-32B dims; derived from qwen_model_config.py) | shrink: no smaller "
            "config found that preserves the key; kept original (fits 8x4)"
        ),
        "id": "08_1x2x8x128_bf16_hs-l1_a2988d",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
            "nomask",
            "nosink",
            "curposTsh",
            "ptSh",
            "tileQ",
            "qSh",
            "outSh",
            "nosw",
            "noblockpad",
            "sepV",
            "qremote",
            "dynchunk",
            "halftile",
            "no_intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:833"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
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
                "shape": [2, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 64],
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
            "sliding_window_size": {"k": "lit", "v": None},
            "attention_sink": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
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
        "id": "09_1x1x8x64_bf16_hs-l1_c82b98",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
            "nomask",
            "sink",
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
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": ["models/demos/gpt_oss/tt/attention/decode.py:208"],
        },
    },
    {
        "op": "ttnn.transformer.paged_scaled_dot_product_attention_decode",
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
                "shape": [2, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 64, 64],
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
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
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
        "id": "10_1x1x8x64_bf16_hs-l1_0c88dc",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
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
            "merged_calls": 6,
            "sources": ["models/demos/gpt_oss/tt/attention/decode.py:208"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_paged_scaled_dot_product_attention_decode(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
