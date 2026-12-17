# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.reduce_scatter_minimal_async`` (multi-device).

17 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 241 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, glm53-flash,
gpt-oss-120b, ideogram-4, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v,
ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, tt-transformers-common,
wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.reduce_scatter_minimal_async"

CASES = [
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [2, 2]->[1, 2] ring 2->2",
        "id": "00_1x1x64x32_bf16_i-dram_mesh1x2_84d771",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim2",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {"models": ["flux.2-dev"], "merged_calls": 1, "sources": ["models/tt_dit/parallel/manager.py:973"]},
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [2, 2]->[1, 2] ring 2->2",
        "id": "01_1x2x32x64_bf16_i-dram_mesh1x2_0ce088",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 23,
            "sources": [
                "models/tt_dit/layers/conv2d.py:629 -> models/tt_dit/parallel/manager.py:973",
                "models/tt_dit/parallel/manager.py:973",
                "models/tt_dit/parallel/manager.py:973 (via models/tt_dit/layers/linear.py:714)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "persistent_output_buffers": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 7, 3]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "intermediate_memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "shrink: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "02_1x1x32x64_bf16_i-l1_mesh1x2_748e68",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "OUTPUT_IS_SHARDED",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:1242"],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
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
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "tt_all_reduce cluster_axis 0 on 1x2 submesh -> reduce_scatter (dtype ccl bf8 ass"
            "umed not applied) | mesh normalized from [1, 2] (axis 0) | shrink: mesh [2, 1]->"
            "[1, 2] ring 2->2 | shrink: memory_config shard spec taken from the recorded outp"
            "ut ([32, 32])"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "03_1x1x32x64_bf16_ws-l1_mesh1x2_cfa24b",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim3",
            "-",
            "INPUT_IS_SHARDED",
            "-",
            "OUTPUT_IS_SHARDED",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 1,
            "sources": ["models/ttt_compat/tt/ccl.py:187"],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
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
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "intermediate_memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "chunks_per_sync": {"k": "lit", "v": 1},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "MLP tt_all_reduce -> reduce_scatter; galaxy-cluster mlp_rs 4/1/1, rs_memory_conf"
            "ig L1 | mesh normalized from [1, 2] (axis 0) | shrink: mesh [2, 1]->[1, 2] ring "
            "2->2 | shrink: memory_config shard spec taken from the recorded output ([32, 32]"
            ")"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "04_1x1x32x64_bf16_ws-l1_mesh1x2_e6b4b6",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim3",
            "-",
            "INPUT_IS_SHARDED",
            "-",
            "OUTPUT_IS_SHARDED",
            "no_mux",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 2,
            "sources": [
                "models/ttt_compat/tt/ccl.py:187",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_1d.py:426",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh kept (axis)",
        "id": "05_1x1x2x64_bf16_i-dram_mesh1x2_981d8e",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line2",
            "dimN_kernels",
            "dim3",
            "runtime_rows",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "llama3.1-8b-dp-galaxy",
                "tt-transformers-common",
                "wan-2.2-t2v",
            ],
            "merged_calls": 50,
            "sources": [
                "models/tt_dit/parallel/manager.py:973",
                "models/tt_dit/parallel/manager.py:973 (via models/tt_dit/layers/linear.py:714)",
                "models/ttt_compat/tt/ccl.py:187",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:1285",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_1d.py:460",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "multi_device_global_semaphore": {"k": "lit", "v": "ccl_manager.rs_ping_pong"},
            "barrier_semaphore": {"k": "lit", "v": "ccl_manager.barrier"},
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
            "2D embedding SP reduce-scatter on seq (PE:236) | mesh normalized from [8, 4] (ax"
            "is 0) | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "06_1x1x256x64_bf16_i-dram_mesh1x3_e64f11",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line3+",
            "dimN_kernels",
            "dim2",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-encoders", "minimax-m3"],
            "merged_calls": 12,
            "sources": [
                "models/demos/deepseek_v3/tt/embedding/embedding2d.py:77",
                "models/demos/minimax_m3/config.py:164",
                "models/tt_dit/parallel/manager.py:973 (via models/tt_dit/layers/linear.py:714)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_llmbox", "bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 2208],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "multi_device_global_semaphore": {"k": "lit", "v": "ccl_manager rs ping-pong"},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "barrier_semaphore": {"k": "lit", "v": "ccl_manager barrier"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 736],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "MeshConfig.allreduce (pad_size=0) | shrink: mesh [1, 4]->[1, 3] ring 4->3",
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": False},
        "id": "07_1x1x32x2208_bf16_i-dram_mesh1x3_bb24ca",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line3+",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-common", "flux.2-dev", "gpt-oss-120b", "minimax-m3"],
            "merged_calls": 39,
            "sources": [
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:180",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:496",
                "models/demos/gpt_oss/config.py:145",
                "models/demos/minimax_m3/config.py:164",
                "models/demos/minimax_m3/tt/attention/operations.py:317",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 672],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "multi_device_global_semaphore": {"k": "lit", "v": "GlobalSemaphore x3 (rs ping-pong)"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0], [0, 1, 2, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "barrier_semaphore": {"k": "lit", "v": "GlobalSemaphore (barrier)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 224],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 224], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "decode tokens per device = 8; final_output_reduce_scatter -> WIDTH_SHARDED [32,3"
            "2] on CoreGrid(x=4,y=7) | shrink: mesh [4, 8]->[1, 3] ring 8->3 | shrink: core g"
            "rids remapped into 8x4 (shard counts/shapes kept)"
        ),
        "id": "08_1x1x8x672_bf16_i-l1_mesh1x3_793c6b",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line3+",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "OUTPUT_IS_SHARDED",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:260"],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "persistent_output_buffers": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "intermediate_memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "MLP2D Llama-3.1-8B; w1/w3 [dim/C, hidden/R], w2 [hidden/R, dim/C]; default (None"
            ") program configs; _all_reduce_tg axis 0 (RS+AG) | mesh normalized from [4, 8] ("
            "axis 0) | shrink: mesh [8, 4]->[1, 3] ring 4->3; bfp->MXFP8_E4M3 (MX acceptance "
            "of this op not verified on device) | shrink: memory_config shard spec taken from"
            " the recorded output ([32, 32])"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "09_1x1x32x96_mxfp8_ws-l1_mesh1x3_83fd21",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line3+",
            "dimN_kernels",
            "dim3",
            "-",
            "INPUT_IS_SHARDED",
            "-",
            "OUTPUT_IS_SHARDED",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "tt-transformers-common"],
            "merged_calls": 6,
            "sources": [
                "models/demos/deepseek_v3/tt/mlp/mlp.py:496",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:220",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:261",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 3], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [1, 4]->[1, 3] ring 4->3",
        "id": "10_1x1x32x96_bf16_i-dram_mesh1x3_d73e5d",
        "kernel_key": [
            "LineReduceScatterProgramFactory",
            "line3+",
            "dimN_kernels",
            "dim3",
            "runtime_rows",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "glm53-flash",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 46,
            "sources": [
                "models/demos/glm53_flash/tt/mesh.py:484",
                "models/tt_dit/parallel/manager.py:973",
                "models/tt_dit/parallel/manager.py:973 (via models/tt_dit/layers/linear.py:714)",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:220",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:261",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[1, 4] ring 8->4",
        "id": "11_1x1x128x32_bf16_i-dram_mesh1x4_e76c80",
        "kernel_key": [
            "RingReduceScatterProgramFactory",
            "ring_even",
            "dimN_kernels",
            "dim2",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {"models": ["flux.2-dev"], "merged_calls": 1, "sources": ["models/tt_dit/parallel/manager.py:973"]},
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf", "wh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
            "persistent_output_buffers": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4",
        "id": "12_1x1x1x128_bf16_i-dram_mesh1x4_405d0b",
        "kernel_key": [
            "RingReduceScatterProgramFactory",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-h3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 43,
            "sources": [
                "models/demos/gpt_oss/config.py:145",
                "models/demos/llama3_70b_galaxy/tt/llama_ccl.py:line_reduce_scatter",
                "models/tt_dit/parallel/manager.py:964",
                "models/tt_dit/parallel/manager.py:973",
                "models/tt_dit/parallel/manager.py:973 (via models/tt_dit/layers/linear.py:714)",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "persistent_output_buffers": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "multi_device_global_semaphore": {"k": "lit", "v": ["s", "s", "s"]},
            "barrier_semaphore": {"k": "lit", "v": "s"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_workers_per_link": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefill RS (QKV) with use_prefetcher=True (demo path, persistent buffers per seq"
            "_len) | shrink: mesh [8, 4]->[1, 4] ring 4->4; bfp->MXFP8_E4M3 (MX acceptance of"
            " this op not verified on device)"
        ),
        "id": "13_1x1x32x128_mxfp8_i-dram_mesh1x4_9eeeb7",
        "kernel_key": [
            "RingReduceScatterProgramFactory",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "no_mux",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 6,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:line_reduce_scatter"],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 3200],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "multi_device_global_semaphore": {"k": "lit", "v": ["s", "s", "s"]},
            "barrier_semaphore": {"k": "lit", "v": "s"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [
                        [1, 0, 3, 0],
                        [1, 1, 3, 1],
                        [1, 2, 3, 2],
                        [1, 3, 3, 3],
                        [0, 0, 0, 0],
                        [4, 0, 7, 0],
                        [0, 1, 0, 1],
                        [4, 1, 7, 1],
                        [0, 2, 0, 2],
                        [4, 2, 5, 2],
                    ],
                    "shape": [32, 32],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "topology": {"k": "lit", "v": "Ring"},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 800],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 800], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "x2 (FF1, FF3) | shrink: mesh [8, 4]->[1, 4] ring 4->4; bfp->MXFP8_E4M3 (MX accep"
            "tance of this op not verified on device) | shrink: core grids remapped into 8x4 "
            "(shard counts/shapes kept)"
        ),
        "id": "14_1x1x32x3200_mxfp8_i-dram_mesh1x4_2b4c0b",
        "kernel_key": [
            "RingReduceScatterProgramFactory",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "OUTPUT_IS_SHARDED",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1310"],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "intermediate_memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "chunks_per_sync": {"k": "lit", "v": 1},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "MLP tt_all_reduce -> reduce_scatter; galaxy-cluster mlp_rs 4/1/1, rs_memory_conf"
            "ig L1 | mesh normalized from [1, 8] (axis 0) | shrink: mesh [8, 1]->[1, 4] ring "
            "8->4 | shrink: memory_config shard spec taken from the recorded output ([32, 32]"
            ")"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "15_1x1x32x128_bf16_ws-l1_mesh1x4_b164d0",
        "kernel_key": [
            "RingReduceScatterProgramFactory",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "INPUT_IS_SHARDED",
            "-",
            "OUTPUT_IS_SHARDED",
            "no_mux",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": [
                "models/ttt_compat/tt/ccl.py:187",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_1d.py:426",
            ],
        },
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "multi_device_global_semaphore": {"k": "lit", "v": "ccl_manager.rs_ping_pong"},
            "barrier_semaphore": {"k": "lit", "v": "ccl_manager.barrier"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "2D embedding SP reduce-scatter on seq (PE:236) | 2D embedding SP reduce-scatter "
            "on seq (PE:236); fixed_height table, forward also trace-captured/replayed | mesh"
            " normalized from [8, 4] (axis 0) | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "16_1x1x48x32_bf16_i-dram_mesh1x3_a8ef7f",
        "kernel_key": ["composite_reduce_scatter", "line3+", "axis1"],
        "covers": {
            "models": ["deepseek-v3-tg", "minimax-m3"],
            "merged_calls": 3,
            "sources": [
                "models/demos/deepseek_v3/tt/embedding/embedding2d.py:77",
                "models/demos/deepseek_v3/tt/mla/mla2d.py:206",
                "models/demos/minimax_m3/config.py:164",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reduce_scatter_minimal_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
