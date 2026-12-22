# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.linear`` (single device).

47 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/matmul.md``),
merged from 720 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, resnet50, tt-transformers-common,
z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.linear"

CASES = [
    {
        "op": "ttnn.linear",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                    "dst_full_sync_en": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [3, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": False,
                    "gather_in0": True,
                    "hop_cores": [[2, 0, 2, 0]],
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "sub_device_id": {"k": "lit", "v": "worker SubDeviceId(1)"},
        },
        "outs": [],
        "notes": (
            "LM head ring matmul (gather_in0, NOT prefetcher-fed: no global_cb); weight DRAM "
            "width-sharded via create_dram_sharded_mem_config_lm_head (padded N 19968; DRAM s"
            "hard width approximate); per-device vocab 19456 | shrink: gather_in0 ring -> 2 c"
            "ores [[0,0,1,0]] + hop (2,0); global_cb dropped by runtime -> num_global_cb_rece"
            "ivers=1 | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8"
            "_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "00_1x1x32x64_mxfp8_ws-l1_48aeff",
        "kernel_key": [
            "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory",
            ["variant", "gather_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["hop_cores", True],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/lm_head.py:160"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [3, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": False,
                    "gather_in0": True,
                    "hop_cores": [[2, 0, 2, 0]],
                    "num_global_cb_receivers": 1,
                    "untilize_out": False,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                    "dst_full_sync_en": True,
                },
            },
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "global_cb": {"k": "lit", "v": "prefetcher GlobalCircularBuffer"},
            "sub_device_id": {"k": "lit", "v": "worker"},
        },
        "outs": [],
        "notes": (
            "BH prefetcher unfused-CCL path: separate w1 ring matmul; BH global CB: 8 sender "
            "cores (col 0) x 3 receivers (24-core ring cols 1-3 rows 0-7), size 656*1088=7137"
            "28 B | BH prefetcher unfused-CCL path: separate w3 ring matmul; BH global CB: 8 "
            "sender cores (col 0) x 3 receivers (24-core ring cols 1-3 rows 0-7), size 656*10"
            "88=713728 B | shrink: gather_in0 ring -> 2 cores [[0,0,1,0]] + hop (2,0); global"
            "_cb dropped by runtime -> num_global_cb_receivers=1 | shrink: shrunk by kernel_k"
            "eys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLO"
            "AT16)"
        ),
        "id": "01_1x1x32x64_mxfp8_ws-l1_9115e4",
        "kernel_key": [
            "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory",
            ["variant", "gather_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["global_cb", True],
            ["prefetcher_pipes", False],
            ["hop_cores", True],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 4,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_mlp.py:150",
                "models/demos/llama3_70b_galaxy/tt/llama_mlp.py:277",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["llama3.1-8b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {"note": "prefetcher ring config"},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "global_cb": {"k": "lit", "v": "prefetcher.global_cb"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefetcher WO ring matmul | shrink: prefetcher ring matmul: global_cb + note-onl"
            "y config dropped by runtime -> K=2 N=2 tiles, in0 on 2 cores | shrink: shrunk by"
            " kernel_keys/matmul.py | shrink: out placement -> DRAM interleaved (no memory_co"
            "nfig: op default) | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> "
            "BFLOAT16)"
        ),
        "id": "02_1x1x32x64_bf16_ws-l1_edd310",
        "kernel_key": [
            "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["global_cb", True],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {"models": ["llama3.1-8b"], "merged_calls": 1, "sources": ["models/ttt_compat/tt/attention.py:1091"]},
    },
    {
        "op": "ttnn.linear",
        "models": ["llama3.1-8b"],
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
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {"note": "prefetcher ring config (matmul_1d_ring_config)"},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "global_cb": {"k": "lit", "v": "prefetcher.global_cb"},
            "sub_device_id": {"k": "lit", "v": "worker_sub_device"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "prefetcher ring matmul; ring core grid/shard shapes not resolved statically | sh"
            "rink: prefetcher ring matmul: global_cb + note-only config dropped by runtime ->"
            " K=2 N=2 tiles, in0 on 2 cores | shrink: shrunk by kernel_keys/matmul.py | shrin"
            "k: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "03_1x1x32x64_bf16_ws-l1_c30f19",
        "kernel_key": [
            "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["global_cb", True],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {"models": ["llama3.1-8b"], "merged_calls": 1, "sources": ["models/ttt_compat/tt/attention.py:888"]},
    },
    {
        "op": "ttnn.linear",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "program config auto-selected (shape dependent); output dtype = input dtype; L1 w"
            "hen tokens<=128 else DRAM | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "04_1x32_bf16_i-dram_59d827",
        "kernel_key": [
            "MatmulMultiCoreProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["pre_transpose", [False, False]],
            ["fp32_acc", False],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 17,
            "sources": [
                "models/demos/gpt_oss/tt/topk.py:307",
                "tt-transformers:src/tt_transformers/modules/lm_head/lm_head_1d.py:149",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "FLOAT32"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "ComputeKernelConfig(init_device_compute_kernel_config, BH)",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "router logits; tokens<=128 -> L1 output; weight [6144,128] bf16 replicated | shr"
            "ink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "05_32x32_bf16_i-dram_24ff4f",
        "kernel_key": [
            "MatmulMultiCoreProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["pre_transpose", [False, False]],
            ["fp32_acc", True],
        ],
        "covers": {"models": ["minimax-m3"], "merged_calls": 1, "sources": ["models/demos/minimax_m3/tt/topk.py:244"]},
    },
    {
        "op": "ttnn.linear",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "mcast_in0": True,
                    "_source": "get_1d_matmul_config: default blocking (no swept entry)",
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "padded rows<=128 -> 1D mcast ttnn.linear. Attention.o_proj | shrink: shrunk by k"
            "ernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, "
            "-> BFLOAT16)"
        ),
        "id": "06_1x32x32_bf16_i-dram_f50f99",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", False],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/layers/linear.py:862 (via ColParallelLinear.forward)"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gemma-4-26b-a4b"],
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
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "note": "GEMMA4_ROUTER_DECODE_1D",
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "in0_block_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {"note": "DecodeLinear default"},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "input prenormed by FusedNormDecode (generic_op); RouterTopk (generic_op) follows"
            " | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "07_1x1x1x32_bf16_i-dram_61e0b7",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b"],
            "merged_calls": 7,
            "sources": [
                "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear down)",
                "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear o_proj)",
                (
                    "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear shared-MLP gate_up / d"
                    "own, router proj)"
                ),
                ("models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear wqkv, GEMMA4_ATTN_DECO" "DE_1D)"),
                "models/demos/gemma4/tt/decode_matmul.py:169 (router proj, router.py:141)",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": True,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "test_single_layer_model: vocab 256 -> 64 per chip; seq_len 32 (one row tile); Ge"
            "mma4Model ctor applies the 4-chip build profile; S=32 is not a multiple of 32*tp"
            " so no seq-parallel | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "08_1x1x32x64_bf16_i-dram_2a53cf",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "tt-transformers-common",
            ],
            "merged_calls": 43,
            "sources": [
                "models/demos/blackhole/qwen36/tt/mtp.py",
                "models/demos/gemma4/tt/attention/operations.py:101",
                "models/demos/gemma4/tt/decode_matmul.py:169 (router proj, op default)",
                "models/demos/gemma4/tt/model.py:1788",
                "models/demos/gemma4/tt/shared_mlp.py:340/394",
                "... +13 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "padded o_proj (prefill_unpadded_o_proj=False for 120b); activation dtype bf16 (s"
            "eq<=32K); no typecast since input already bf8 | shrink: shrunk by kernel_keys/ma"
            "tmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "09_1x1x32x96_mxfp8_i-dram_50c7e3",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gpt-oss-120b"],
            "merged_calls": 7,
            "sources": [
                "models/demos/gemma4/tt/vision/embedders.py:270",
                "models/demos/gpt_oss/tt/attention/operations.py:129",
                "models/demos/gpt_oss/tt/attention/operations.py:25",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "mcast_in0": True,
                    "_source": "get_1d_matmul_config: default blocking (no swept entry)",
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "padded rows<=128 -> 1D mcast ttnn.linear. o_proj (decode) | shrink: shrunk by ke"
            "rnel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -"
            "> BFLOAT16)"
        ),
        "id": "10_1x1x2x32_bf16_i-dram_9f6885",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders", "glm53-flash"],
            "merged_calls": 37,
            "sources": [
                ("models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill (pf_" "mm eh)"),
                ("models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill (pf_" "mm qa_kva)"),
                "models/demos/glm53_flash/tt/dsa.py:1338",
                "models/demos/glm53_flash/tt/dsa.py:_stem",
                "models/demos/glm53_flash/tt/moe.py:_scores",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "mcast_in0": True,
                    "_source": "get_1d_matmul_config: default blocking (no swept entry)",
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "padded rows<=128 -> 1D mcast ttnn.linear. Attention.qkv_proj (decode) | shrink: "
            "shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if bl"
            "ock-float, -> BFLOAT16)"
        ),
        "id": "11_2x32_bf16_i-dram_6f7fd8",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 5,
            "sources": ["models/tt_dit/layers/linear.py:862 (via ColParallelLinear.forward)"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": "silu",
                    "mcast_in0": True,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "w1 (gate) fused SILU, 44 cores 11x4 | shrink: shrunk by kernel_keys/matmul.py | "
            "shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "12_1x1x1x64_bf16_i-l1_c9f03e",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", ["SFPU_ACTIVATION", "silu"]],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 5,
            "sources": ["models/demos/blackhole/qwen36/tt/mlp.py"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "shared expert down | shrink: shrunk by kernel_keys/matmul.py | shrink: block-flo"
            "at -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "13_1x1x1x96_bf16_i-dram_d12aeb",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux.2-dev",
                "gemma-4-26b-a4b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 103,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/blackhole/qwen36/tt/mlp.py",
                "models/demos/blackhole/qwen36/tt/model.py",
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "... +10 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 19, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "mcast_in0": True,
                    "_source": "get_1d_matmul_config: default blocking (no swept entry)",
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 19, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "padded rows<=128 -> 1D mcast ttnn.linear. CLIPAttention.q_proj | padded rows<=12"
            "8 -> 1D mcast ttnn.linear. CLIPAttention.k_proj | padded rows<=128 -> 1D mcast t"
            "tnn.linear. CLIPAttention.v_proj | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "14_1x19x64_bf16_i-dram_2ee752",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "minimax-m3"],
            "merged_calls": 51,
            "sources": [
                "models/demos/minimax_m3/tt/vision/common.py:126",
                "models/tt_dit/layers/linear.py:862",
                "models/tt_dit/layers/linear.py:862 (via ColParallelLinear.forward)",
                "models/tt_dit/layers/linear.py:862 (via RowParallelLinear.forward)",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 288, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 288],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode tokens per device = 8; MoE (non-optimized: _moe_cls -> MoE since mesh is "
            "not QUAD 16x8 and fabric FABRIC_1D); experts/device = 256/32 = 8; dispatch rows "
            "D=4; Experts._forward (default non-quad path): batched linear over 8 local exper"
            "ts, w1/w3 bfp4, w2 bfp8, DRAM interleaved, transpose_b; no program_config (auto)"
            " | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> BFLOAT16 (MX"
            " matmul rejects transpose_a/b)"
        ),
        "id": "15_1x2x32x128_bf16_i-l1_5a160b",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tt/experts.py:421", "models/demos/deepseek_v3/tt/experts.py:422"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "input_tensor_b": {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "LMHead1D prefill: vocab sharded over 8 cols (16160/device), replicated over rows"
            "; program config auto | shrink: shrunk by kernel_keys/matmul.py | shrink: block-"
            "float -> BFLOAT16 (MX matmul rejects transpose_a/b)"
        ),
        "id": "16_1x1x1x96_bf16_i-dram_636aa3",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 7,
            "sources": [
                "models/demos/deepseek_v3/tt/experts.py:433",
                "models/demos/deepseek_v3/tt/lm_head1d.py:201",
                "models/demos/deepseek_v3/tt/lm_head1d.py:243",
                "models/demos/deepseek_v3/tt/moe_gate.py:302",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "core_grid": {"k": "lit", "v": None},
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
            "program_config": {"k": "lit", "v": None},
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "MLP2D Llama-3.1-8B; w1/w3 [dim/C, hidden/R], w2 [hidden/R, dim/C]; default (None"
            ") program configs; L1_WIDTH_SHARDED output w/o shard spec (auto) | shrink: shrun"
            "k by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-f"
            "loat, -> BFLOAT16)"
        ),
        "id": "17_1x1x32x96_mxfp8_i-l1_8aaecf",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:307",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:316",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:350",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 40],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 40],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": True,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 40],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if "
            "block-float, -> BFLOAT16)"
        ),
        "id": "18_1x1x1x32_mxfp8_ws-l1_431a89",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 1,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:40"
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": True,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                    "dst_full_sync_en": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 16, 8],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "fc 2048->1000 (tile-padded 1024 = 32 cores x per_core_N 1); weight/bias default "
            "nn.Linear preprocessing (bf16 TILE), to_device default DRAM; out L1_WIDTH_SHARDE"
            "D_MEMORY_CONFIG (no shard spec) | shrink: shrunk by kernel_keys/matmul.py | shri"
            "nk: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "19_1x1x16x64_mxfp8_ws-l1_4c5a9f",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": ["models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:44"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["llama3.1-8b"],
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
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "note": "prefetcher ring config",
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "in0_block_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "FF1/FF3 decode (layers 0-30); x2 (w1,w3); prefetcher forces decoder-0 dtype BFP4"
            " for all layers | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float "
            "-> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "20_1x1x32x64_bf16_ws-l1_ab8f97",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["llama3.1-8b"],
            "merged_calls": 3,
            "sources": [
                "models/ttt_compat/tt/mlp.py:207",
                "models/ttt_compat/tt/mlp.py:224",
                "models/ttt_compat/tt/mlp.py:379",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shared expert gate | shrink: shrunk by kernel_keys/matmul.py",
        "id": "21_1x1x1x96_bf16_i-dram_72b080",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", False],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["qwen3.6-35b-a3b"],
            "merged_calls": 3,
            "sources": ["models/demos/blackhole/qwen36/tt/moe/shared.py"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": False,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "BH compute grid assumed 11x10 (per_core_M=ceil(M_tiles/110)) | shrink: shrunk by"
            " kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float"
            ", -> BFLOAT16)"
        ),
        "id": "22_1x1x64x32_mxfp8_i-dram_f924d2",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", True],
            ["act", None],
        ],
        "covers": {"models": ["gpt-oss-120b"], "merged_calls": 2, "sources": ["models/demos/gpt_oss/tt/topk.py:252"]},
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shared expert gate | shrink: shrunk by kernel_keys/matmul.py",
        "id": "23_1x1x64x96_bf16_i-dram_ba4566",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "minimax-m3", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 9,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/shared.py",
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/gemma4/tt/decode_matmul.py:169 (router proj)",
                "models/demos/minimax_m3/tt/attention/msa.py:103",
                "models/demos/minimax_m3/tt/attention/msa.py:116",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 96],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "program config auto-selected (shape dependent); output dtype = input dtype; L1 w"
            "hen tokens<=128 else DRAM | shrink: shrunk by kernel_keys/matmul.py | shrink: bl"
            "ock-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "24_64x96_mxfp8_i-dram_48b02a",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {"models": ["gpt-oss-120b"], "merged_calls": 8, "sources": ["models/demos/gpt_oss/tt/topk.py:307"]},
    },
    {
        "op": "ttnn.linear",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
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
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; MoE sh"
            "ared expert gate_up (2048/32=64 x2) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "25_1x1x64x32_bf16_i-dram_e10fd3",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 4,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer.keys",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:swiglu_prefill",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "shared expert gate/up (x2); progcfg prefill if S>32 else 1D decode (unresolved f"
            "ields) | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_"
            "E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "26_1x1x64x96_bf16_i-dram_d7afd7",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["qwen3.6-35b-a3b"],
            "merged_calls": 1,
            "sources": ["models/demos/blackhole/qwen36/tt/mlp.py"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 32], "orientation": "COL_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": True,
                    "fuse_batch": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 48, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "program config = vision linear_program_config re-derived in pure python for a 12"
            "x10 BH grid; vision fc2 | fix: in0 shard spec = fc1 output's (COL_MAJOR, transpo"
            "sed 2D config blocks) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "27_1x1x48x64_bf16_bs-l1_24dcf6",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["BLOCK_SHARDED", "L1"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/minimax_m3/tt/vision/common.py:126"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "input_tensor_b": {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fused_activation": None,
                    "fuse_batch": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "wkv_b1 batched (program config batch=24 padded heads) | shrink: shrunk by kernel"
            "_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> BF"
            "LOAT16)"
        ),
        "id": "28_1x2x32x32_bf16_i-dram_77898e",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["HEIGHT_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, False]],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1653",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1695",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": True,
                    "fuse_batch": False,
                },
            },
            "memory_config": {"layout": "BLOCK_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 48, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "BLOCK_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "program config = vision linear_program_config re-derived in pure python for a 12"
            "x10 BH grid; vision fc1 | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "29_1x1x48x64_bf16_i-l1_c79acc",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["BLOCK_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/minimax_m3/tt/vision/common.py:126"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "30_1x1x64x64_bf16_i-dram_1410d1",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3.6-27b",
                "tt-transformers-common",
            ],
            "merged_calls": 58,
            "sources": [
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/gemma4/tt/decode_matmul.py:169 (router proj)",
                "models/demos/gemma4/tt/vision/embedders.py:385",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/llama3_70b_galaxy/tt/llama_mlp.py:forward_prefill",
                "... +15 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {"k": "lit", "v": None},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefill QKV; get_prefill_proj_config -> None for gpt-oss-120b (prefill_proj_2d=F"
            "alse) so ttnn picks the program config (shape-dependent) | shrink: shrunk by ker"
            "nel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, ->"
            " BFLOAT16)"
        ),
        "id": "31_1x1x64x64_mxfp8_i-dram_6209f7",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 18,
            "sources": [
                "models/demos/gpt_oss/tt/attention/operations.py:129",
                "models/demos/gpt_oss/tt/attention/operations.py:25",
                "models/demos/gpt_oss/tt/topk.py:307",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "note": "prefill_program(C,K,N) (inferred)",
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "in0_block_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 2],
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA ds"
            "_gb (TP32 -> 2 heads/chip); N padded to tile; lowrank N = f_a128+g_a128+b2 (padd"
            "ed) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "32_1x1x64x32_bf16_i-dram_8ef61f",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 25,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/kda_prefill_tp.py:pf_mm",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer.keys",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:FusedRouter",
                ("models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill (pf_" "mm qa_kva)"),
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:pf_mm",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
                "k": "t",
                "shape": [64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "shared expert down | shrink: shrunk by kernel_keys/matmul.py | shrink: block-flo"
            "at -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "33_1x1x64x64_bf16_i-dram_867a2d",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "gemma-4-26b-a4b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 59,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/blackhole/qwen36/tt/mlp.py",
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/attention/operations.py:101",
                "models/demos/gemma4/tt/attention/operations.py:943",
                "... +8 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["minimax-m3"],
        "phase": "vision",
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
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fuse_batch": False,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "program config = vision linear_program_config re-derived in pure python for a 12"
            "x10 BH grid; vision out_proj | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "34_1x1x64x64_bf16_i-dram_64a95e",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 18,
            "sources": ["models/demos/minimax_m3/tt/vision/common.py:126"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fused_activation": None,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode tokens per device = 8; MoEGate gate_proj bf16 weight replicated | shrink:"
            " shrunk by kernel_keys/matmul.py"
        ),
        "id": "35_1x1x8x64_bf16_i-l1_86b30e",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["roles", [True, False]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:302"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["z-image-turbo"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias": {
                "k": "t",
                "shape": [64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {"k": "lit", "v": None},
            "activation": {"k": "lit", "v": None},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "36_64x64_bf16_i-dram_3d622d",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", True],
            ["act", None],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:461",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:494",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fused_activation": None,
                    "fuse_batch": False,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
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
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); shared expert w2 PC: K=8 tiles -> in0_block_w 8, per_cor"
            "e_N 32, subblock_w 4 | shrink: shrunk by kernel_keys/matmul.py | shrink: block-f"
            "loat -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "37_1x1x8x32_bf16_i-dram_2489d8",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, False]],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/mlp/mlp.py:487"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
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
            "input_tensor_b": {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fused_activation": None,
                    "fuse_batch": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "fused wq_a|wkv_a; program config build_prefill_matmul_program_config with overri"
            "de grid 6x6 (#41501) | shrink: shrunk by kernel_keys/matmul.py | shrink: block-f"
            "loat -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "38_1x1x32x64_bf16_i-dram_c0c172",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, False]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 6,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1636",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1748",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2653",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:457",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:458",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["tt-transformers-common"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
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
                "k": "t",
                "shape": [64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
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
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "transpose_mcast": False,
                    "fused_activation": None,
                    "fuse_batch": True,
                    "out_block_h": 1,
                    "out_block_w": 1,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bia"
            "s, if block-float, -> BFLOAT16)"
        ),
        "id": "39_1x1x64x64_bf16_i-dram_2d9f45",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.3-70b-galaxy", "tt-transformers-common"],
            "merged_calls": 50,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_mlp.py:forward_prefill",
                "models/ttt_compat/tt/mlp.py:207",
                "models/ttt_compat/tt/mlp.py:224",
                "models/ttt_compat/tt/mlp.py:379",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:506",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gemma-4-12b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                "fields": {
                    "note": "prefill_progcfg auto",
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "in0_block_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 2],
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sliding o_proj (row-parallel partials, reduced by the seq-parallel reduce_scatte"
            "r) | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3"
            " (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "40_1x1x64x64_bf16_i-dram_999e99",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-31b", "llama3.1-8b"],
            "merged_calls": 52,
            "sources": [
                (
                    "models/demos/gemma4/tt/dram_sharded.py:819 (DramShardedLinear prefill via attent"
                    "ion/operations.py:97)"
                ),
                "models/demos/gemma4/tt/dram_sharded.py:819 (SharedMLP down, shared_mlp.py:394)",
                ("models/demos/gemma4/tt/dram_sharded.py:819 (SharedMLP gate_up, shared_mlp.py:340" ")"),
                "models/demos/gemma4/tt/dram_sharded.py:819 (down)",
                "models/demos/gemma4/tt/dram_sharded.py:819 (gate_up)",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 1, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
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
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bia"
            "s, if block-float, -> BFLOAT16)"
        ),
        "id": "41_1x1x32x64_bf16_ws-l1_25ee9e",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", False],
            ["multicore_pipeline", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-31b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 50,
            "sources": [
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, o_proj)",
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, wqkv)",
                "models/demos/gemma4/tt/dram_sharded.py:762",
                "models/ttt_compat/tt/lm_head.py:257",
                "models/ttt_compat/tt/mlp.py:207",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 1, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode tokens per device = 8; shared expert w2: k=8 tiles/8 shards, n=224/28 -> "
            "per_core_N 8, in0_block_w 8 | shrink: shrunk by kernel_keys/matmul.py | shrink: "
            "block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "42_1x1x8x32_bf16_ws-l1_2b2c6d",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", False],
            ["multicore_pipeline", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mlp/mlp.py:489"],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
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
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "input_tensor_b": {
                "k": "t",
                "shape": [1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 1, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "fused wq_a|wkv_a DRAM-sharded | shrink: shrunk by kernel_keys/matmul.py | shrink"
            ": block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "43_1x1x8x64_bf16_ws-l1_9934da",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", False],
            ["multicore_pipeline", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 12,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2250",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2448",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2599",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:489",
                "models/ttt_compat/tt/attention.py:1138",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 2, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "grid 8x8 (64 cores; ROW dispatch); input shards=8, output shards=56; WH dram_gri"
            "d 12x1; TT_DRAM_SHARDED_MULTICORE unset -> with_dram_sharded_cores_per_bank no-o"
            "p | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 "
            "(bias, if block-float, -> BFLOAT16)"
        ),
        "id": "44_1x1x32x64_bf16_ws-l1_ce20bd",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", True],
            ["multicore_pipeline", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 2,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:146",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:366",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["gemma-4-12b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [128, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 2, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
            },
            "compute_kernel_config": {"k": "lit", "v": None},
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "dtype": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "sliding: ConcatHeadsDecode (generic_op, GEMMA4_CONCAT_HEADS_SHARDED) writes the "
            "o_proj activation layout | shrink: shrunk by kernel_keys/matmul.py | shrink: blo"
            "ck-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "45_1x1x1x128_bf16_ws-l1_e6083d",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", True],
            ["multicore_pipeline", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3", "gemma-4-12b", "gemma-4-31b"],
            "merged_calls": 17,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:146",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:366",
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, o_proj)",
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, wqkv)",
                "models/demos/gemma4/tt/dram_sharded.py:652 (down)",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.linear",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [128, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [128, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                "fields": {"in0_block_w": 2, "per_core_M": 1, "per_core_N": 1, "fused_activation": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode tokens per device = 8; shared expert (moe_intermediate 2048/8=256 per dev"
            "ice) w1/w3 bfp8 DRAM-sharded: k=224/56, n=8 tiles/8 inner shards -> per_core_N 1"
            ", in0_block_w 16 | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float"
            " -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "46_1x1x8x128_bf16_ws-l1_851e02",
        "kernel_key": [
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["in1_tile_transpose", False],
            ["in0_multishard", True],
            ["multicore_pipeline", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 10,
            "sources": [
                "models/demos/deepseek_v3/tt/mlp/mlp.py:460",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:461",
                "models/ttt_compat/tt/attention.py:1138",
                "models/ttt_compat/tt/attention.py:888",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_linear(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
