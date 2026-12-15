# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_gather_async`` (multi-device).

29 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 547 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
glm53-flash, gpt-oss-120b, ideogram-4, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b,
qwen3.6-35b-a3b, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_gather_async"

CASES = [
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "use_broadcast": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 3, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted. wo_ag_decode (ROW_MAJOR in"
            "put) | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "id": "00_1x1x1x32_bf16_i-l1_mesh1x3_babe81",
        "kernel_key": ["AllGatherViaBroadcastFactory", "line3+", "Linear", "axis1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2581"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["flux.2-dev"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 1, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
        "id": "01_1x1x32x32_bf16_i-dram_mesh1x2_516d5d",
        "kernel_key": ["DefaultMeshWorkloadFactory", "line2", "Linear", "axis1", "-", "-", "mux", "fwd", "gather_dim1"],
        "covers": {
            "models": ["flux.2-dev"],
            "merged_calls": 5,
            "sources": [
                ("models/tt_dit/models/vae/vae.py:81 (_all_gather_hw) -> models/tt_dit/parallel/ma" "nager.py:926"),
                (
                    "models/tt_dit/models/vae/vae_flux2.py:180 (_all_gather_hw) -> models/tt_dit/para"
                    "llel/manager.py:926"
                ),
                (
                    "models/tt_dit/models/vae/vae_flux2.py:282 (_all_gather_hw) -> models/tt_dit/para"
                    "llel/manager.py:926"
                ),
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "persistent_output_buffer": {"k": "lit", "v": "ping-pong persistent"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
        "notes": "mesh normalized from [2, 2] (axis 0) | shrink: mesh [2, 2]->[1, 2] ring 2->2",
        "id": "02_1x1x32x32_bf16_i-dram_mesh1x2_f438e4",
        "kernel_key": ["DefaultMeshWorkloadFactory", "line2", "Linear", "axis1", "-", "-", "mux", "fwd", "gather_dim2"],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "wan-2.2-t2v",
            ],
            "merged_calls": 51,
            "sources": [
                ("models/tt_dit/models/transformers/wan2_2/transformer_wan.py:656 -> manager.py:92" "6"),
                ("models/tt_dit/parallel/manager.py:925 (models/tt_dit/models/vae/vae_wan2_1.py:18" "4)"),
                ("models/tt_dit/parallel/manager.py:925 (via linear.py ColParallel FSDP weight gat" "her)"),
                ("models/tt_dit/parallel/manager.py:925 (via models/tt_dit/encoders/transformer.py" ":1059)"),
                "models/tt_dit/parallel/manager.py:926",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "persistent_output_buffer": {"k": "lit", "v": "ping-pong persistent"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
        "notes": "shrink: mesh kept (axis)",
        "id": "03_1x1x2x32_bf16_i-dram_mesh1x2_695c3f",
        "kernel_key": ["DefaultMeshWorkloadFactory", "line2", "Linear", "axis1", "-", "-", "mux", "fwd", "gather_dim3"],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "tt-transformers-common",
                "wan-2.2-t2v",
            ],
            "merged_calls": 69,
            "sources": [
                "models/tt_dit/blocks/attention.py:341 -> manager.py:926",
                "models/tt_dit/blocks/transformer_block.py:270 -> manager.py:926",
                "models/tt_dit/blocks/transformer_block_opt.py:373 -> manager.py:926",
                "models/tt_dit/encoders/t5/model_t5.py:297 -> manager.py:926",
                "models/tt_dit/encoders/t5/model_t5.py:447 -> manager.py:926",
                "... +28 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
            "prefill norm all-gather; num_links=get_num_links(1) assumed 4 on galaxy cluster "
            "| shrink: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "04_1x1x32x32_bf16_i-dram_mesh1x2_345c75",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line2",
            "Linear",
            "axis_none_1d",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/ttt_compat/tt/distributed_norm.py:177"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 2], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
            "force-argmax; logits replicated (shard_vocab=False) so gather concatenates n cop"
            "ies | shrink: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "05_1x1x32x32_bf16_i-dram_mesh1x2_c7fe72",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line2",
            "Linear",
            "axis_none_1d",
            "-",
            "-",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": [
                "models/common/sampling/tt_sampling.py:1198",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:550",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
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
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 7, 3]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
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
        "notes": (
            "attn_norm all-gather of fractured residual before non-distributed RMSNorm; galax"
            "y-cluster Llama-3.1-8B ag_config (attn_ln_ag 4/10/1, ffn_ln_ag 4/25/1); output m"
            "em assumed = norm sharded input | shrink: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "06_1x1x32x32_bf16_ws-l1_mesh1x2_f63d46",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line2",
            "Linear",
            "axis_none_1d",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/ttt_compat/tt/distributed_norm.py:143"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["flux.2-dev"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 3], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 1, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[1, 3] ring 8->3",
        "id": "07_1x1x32x32_bf16_i-dram_mesh1x3_5d201d",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "flux.2-dev", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 21,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1726",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2664",
                ("models/tt_dit/models/vae/vae.py:81 (_all_gather_hw) -> models/tt_dit/parallel/ma" "nager.py:926"),
                (
                    "models/tt_dit/models/vae/vae_flux2.py:180 (_all_gather_hw) -> models/tt_dit/para"
                    "llel/manager.py:926"
                ),
                (
                    "models/tt_dit/models/vae/vae_flux2.py:282 (_all_gather_hw) -> models/tt_dit/para"
                    "llel/manager.py:926"
                ),
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 2, "ring_size": 3, "wraps": True},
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
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 96, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); DSA all_gath"
            "er_rows of latent c (also indexer k/g) | mesh normalized from [8, 4] (axis 0) | "
            "shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "id": "08_1x1x32x64_bf16_i-dram_mesh1x3_74e20c",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim2",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux.2-dev",
                "glm53-flash",
                "ltx-2.3",
                "minimax-m3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 55,
            "sources": [
                "models/demos/glm53_flash/tt/mesh.py:467",
                "models/demos/minimax_m3/config.py:144",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:713 -> manager.py:926",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:714 -> manager.py:926",
                ("models/tt_dit/models/transformers/wan2_2/transformer_wan.py:656 -> manager.py:92" "6"),
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": -1, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 224],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 672],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted. lm_head all_gather (prefil"
            "l) | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "id": "09_1x1x1x224_bf16_i-dram_mesh1x3_4853ff",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.2-dev",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-m3",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 103,
            "sources": [
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:150",
                "models/demos/deepseek_v3/tt/embedding/embedding1d.py:197",
                "models/demos/deepseek_v3/tt/mlp/mlp.py:442",
                "models/demos/deepseek_v3/tt/model/row_batched_model.py:586",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:201",
                "... +51 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted. norm stats AG | shrink: me"
            "sh [4, 8]->[1, 3] ring 8->3"
        ),
        "id": "10_1x1x8x32_bf16_i-dram_mesh1x3_7eb58d",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "-",
            "-",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:202"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted.  | shrink: mesh [4, 8]->[1"
            ", 3] ring 8->3"
        ),
        "id": "11_1x1x8x32_bf16_i-dram_mesh1x3_a9d480",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "-",
            "OUTPUT_IS_SHARDED",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:202"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": -1, "ring_size": 3, "wraps": True},
        "args": [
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
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 672],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted. lm_head all_gather | shrin"
            "k: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "id": "12_1x1x8x224_bf16_ws-l1_mesh1x3_5548ee",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "INPUT_IS_SHARDED",
            "-",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:209",
                "models/demos/deepseek_v3/tt/model/row_batched_model.py:363",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 1, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "num_workers_per_link": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted.  | shrink: mesh [4, 8]->[1"
            ", 3] ring 8->3"
        ),
        "id": "13_1x1x8x32_bf16_ws-l1_mesh1x3_566896",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "INPUT_IS_SHARDED",
            "-",
            "no_mux",
            "fwd",
            "gather_dim1",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2254"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 96], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "HF_MODEL=Llama-3.1-8B (dim 4096, eps 1e-5); input sharded on last dim across mes"
            "h cols | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "14_1x1x1x32_bf16_ws-l1_mesh1x3_23a090",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis1",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["deepseek-v3", "deepseek-v3-tg", "tt-transformers-common"],
            "merged_calls": 12,
            "sources": [
                "models/demos/deepseek_v3/tt/mlp/mlp.py:442",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:201",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:236",
                "tt-transformers:src/tt_transformers/modules/mlp/mlp_2d.py:281",
                "tt-transformers:src/tt_transformers/modules/rmsnorm/rmsnorm_2d.py:181",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 3], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "force-argmax; logits replicated (shard_vocab=False) so gather concatenates n cop"
            "ies | shrink: mesh [1, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "15_1x1x32x32_bf16_i-dram_mesh1x3_bbedeb",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "line3+",
            "Linear",
            "axis_none_1d",
            "-",
            "-",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:550"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 0, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 0},
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "multi_device_global_semaphore": {"k": "lit", "v": ["sem", "sem"]},
            "persistent_output_tensor": {
                "k": "t",
                "shape": [4, 1, 1, 256],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "subdevice_id": {"k": "lit", "v": "worker"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [4, 1, 1, 256],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefill ring all-gather (LM_HEAD; persistent output buffer) | shrink: mesh [8, 4"
            "]->[1, 4] ring 4->4; bfp->MXFP8_E4M3 (MX acceptance of this op not verified on d"
            "evice)"
        ),
        "id": "16_1x1x1x256_mxfp8_i-dram_mesh1x4_2fb7ee",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim0",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 13,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:ring_all_gather"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "persistent_output_buffer": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[1, 4] ring 8->4",
        "id": "17_1x1x32x64_f32_i-dram_mesh1x4_9aea4e",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim2",
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "ideogram-4",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "qwen3-32b-galaxy",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 31,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_ccl.py:ring_all_gather",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:778 -> manager.py:926",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:779 -> manager.py:926",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:1099 -> manager.py:926",
                "models/tt_dit/models/transformers/ltx/transformer_ltx.py:1103 -> manager.py:926",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["qwen3.6-27b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "rms stats gather. final norm | shrink: mesh kept (axis)",
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "18_1x1x1x32_bf16_i-dram_mesh1x4_dc848d",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 91,
            "sources": [
                "models/common/rmsnorm.py",
                "models/common/sampling/tt_sampling.py:all_gather",
                "models/demos/gpt_oss/config.py:166",
                "models/demos/gpt_oss/config.py:194",
                "models/demos/llama3_70b_galaxy/tt/llama_ccl.py:ring_all_gather",
                "... +19 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "multi_device_global_semaphore": {"k": "lit", "v": ["sem", "sem"]},
            "persistent_output_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "subdevice_id": {"k": "lit", "v": "worker"},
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
            "prefill ring all-gather (LAYERNORM stats; persistent output buffer) | shrink: me"
            "sh [8, 4]->[1, 4] ring 4->4"
        ),
        "id": "19_1x1x32x32_bf16_i-dram_mesh1x4_021af7",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            "-",
            "-",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": [
                "models/common/sampling/tt_sampling.py:force_argmax",
                "models/demos/llama3_70b_galaxy/tt/llama_ccl.py:ring_all_gather",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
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
            },
            {"k": "lit", "v": 3},
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "multi_device_global_semaphore": {"k": "lit", "v": ["sem", "sem"]},
            "persistent_output_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 3200],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 1600], "orientation": "ROW_MAJOR"},
                },
            },
            "barrier_semaphore": {"k": "lit", "v": None},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [
                        [2, 0, 4, 0],
                        [6, 0, 6, 0],
                        [6, 1, 6, 1],
                        [6, 2, 6, 2],
                        [7, 0, 7, 0],
                        [0, 1, 4, 1],
                        [5, 0, 5, 0],
                        [5, 1, 5, 1],
                        [5, 2, 5, 2],
                        [7, 1, 7, 1],
                        [0, 2, 2, 2],
                        [1, 0, 1, 0],
                    ],
                    "shape": [32, 160],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "subdevice_id": {"k": "lit", "v": "worker"},
            "use_optimal_ccl_for_llama": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 3200],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 1600], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "gather FF2 input over 4 columns into persistent BINARY_MUL buffer (Qwen3-32B dim"
            "s; derived from qwen_model_config.py) | shrink: mesh [8, 4]->[1, 4] ring 4->4; b"
            "fp->MXFP8_E4M3 (MX acceptance of this op not verified on device) | shrink: core "
            "grids remapped into 8x4 (shard counts/shapes kept)"
        ),
        "id": "20_1x1x32x800_mxfp8_ws-l1_mesh1x4_e15469",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1488"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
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
            "prefill norm all-gather; num_links=get_num_links(1) assumed 4 on galaxy cluster "
            "| shrink: mesh [1, 8]->[1, 4] ring 8->4"
        ),
        "ccl": {"cluster_axis": None, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "21_1x1x32x32_bf16_i-dram_mesh1x4_c43ca8",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis_none_1d",
            "-",
            "-",
            "mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 9,
            "sources": ["models/ttt_compat/tt/attention.py:1455", "models/ttt_compat/tt/distributed_norm.py:177"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sampling_force_argmax gather (galaxy-cluster 4 links/10 chunks/1 worker) | shrin"
            "k: mesh [1, 8]->[1, 4] ring 8->4; bfp->MXFP8_E4M3 (MX acceptance of this op not "
            "verified on device)"
        ),
        "ccl": {"cluster_axis": None, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "22_1x1x32x32_mxfp8_i-dram_mesh1x4_d959a4",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis_none_1d",
            "-",
            "-",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_sampling.py:1198"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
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
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 7, 3]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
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
        "notes": (
            "attn_norm all-gather of fractured residual before non-distributed RMSNorm; galax"
            "y-cluster Llama-3.1-8B ag_config (attn_ln_ag 4/10/1, ffn_ln_ag 4/25/1); output m"
            "em assumed = norm sharded input | shrink: mesh [1, 8]->[1, 4] ring 8->4"
        ),
        "ccl": {"cluster_axis": None, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "23_1x1x32x32_bf16_ws-l1_mesh1x4_2e6229",
        "kernel_key": [
            "DefaultMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis_none_1d",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "no_mux",
            "fwd",
            "gather_dim3",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/ttt_compat/tt/distributed_norm.py:143"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 1, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "multi_device_global_semaphore": {"k": "lit", "v": ["sem", "sem"]},
            "persistent_output_tensor": {"k": "lit", "v": None},
            "barrier_semaphore": {"k": "lit", "v": "sem"},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [
                        [1, 0, 3, 0],
                        [1, 1, 3, 1],
                        [1, 2, 3, 2],
                        [1, 3, 3, 3],
                        [0, 0, 0, 0],
                        [4, 0, 4, 0],
                        [7, 0, 7, 0],
                        [0, 1, 0, 1],
                        [4, 1, 4, 1],
                        [7, 1, 7, 1],
                        [0, 2, 0, 2],
                        [4, 2, 4, 2],
                        [7, 2, 7, 2],
                        [0, 3, 0, 3],
                        [4, 3, 4, 3],
                        [7, 3, 7, 3],
                        [5, 0, 6, 0],
                        [5, 1, 6, 1],
                        [5, 2, 6, 2],
                        [5, 3, 6, 3],
                    ],
                    "shape": [32, 128],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "subdevice_id": {"k": "lit", "v": "worker"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [
                            [1, 0, 3, 0],
                            [1, 1, 3, 1],
                            [1, 2, 3, 2],
                            [1, 3, 3, 3],
                            [0, 0, 0, 0],
                            [4, 0, 4, 0],
                            [7, 0, 7, 0],
                            [0, 1, 0, 1],
                            [4, 1, 4, 1],
                            [7, 1, 7, 1],
                            [0, 2, 0, 2],
                            [4, 2, 4, 2],
                            [7, 2, 7, 2],
                            [0, 3, 0, 3],
                            [4, 3, 4, 3],
                            [7, 3, 7, 3],
                            [5, 0, 6, 0],
                            [5, 1, 6, 1],
                            [5, 2, 6, 2],
                            [5, 3, 6, 3],
                        ],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            }
        ],
        "notes": (
            "BH unfused: gather users across columns | shrink: mesh [8, 4]->[1, 4] ring 4->4;"
            " per-device shapes kept (coupled op) | shrink: core grids remapped into 8x4 (sha"
            "rd counts/shapes kept)"
        ),
        "id": "24_1x8x8x128_bf16_hs-l1_mesh1x4_874c25",
        "kernel_key": [
            "LlamaShardedMeshWorkloadFactory",
            "ring_even",
            "Ring",
            "axis1",
            [1, 8, 32, 128],
            "HEIGHT_SHARDED/L1",
            "HEIGHT_SHARDED/L1",
        ],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:867"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["wan-2.2-t2v"],
        "phase": "vae",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 52, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
            "persistent_output_buffer": {"k": "lit", "v": "ag ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 104, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "CCLManager.all_gather_persistent_buffer (no hyperparams); VAE ccl manager is Lin"
            "ear | mesh normalized from [2, 2] (axis 0) | shrink: mesh [2, 2]->[1, 2] ring 2-"
            ">2"
        ),
        "id": "25_1x1x1x52x32_bf16_i-dram_mesh1x2_eeda1f",
        "kernel_key": ["composite_all_gather(Linear)", "line2", "Linear", "axis1", "dim_second_last"],
        "covers": {
            "models": ["wan-2.2-t2v"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/parallel/manager.py:925 (models/tt_dit/models/vae/vae_wan2_1.py:18" "8)"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 16],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "multi_device_global_semaphore": {"k": "lit", "v": "ccl_manager.ag_ping_pong"},
            "barrier_semaphore": {"k": "lit", "v": "ccl_manager.barrier"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 48],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "2D embedding SP token all-gather (PE:213 -> MeshConfig.allgather) | 2D embedding"
            " SP token all-gather (PE:213 -> MeshConfig.allgather); fixed_height table, forwa"
            "rd also trace-captured/replayed | mesh normalized from [8, 4] (axis 0) | shrink:"
            " mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "26_1x1x1x16_u32_i-dram_mesh1x3_d9cb48",
        "kernel_key": ["composite_all_gather(Linear)", "line3+", "Linear", "axis1", "dim_last"],
        "covers": {"models": ["minimax-m3"], "merged_calls": 4, "sources": ["models/demos/minimax_m3/config.py:144"]},
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 3], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 3, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "5D BTHWC gather, no hyperparams | mesh normalized from [4, 8] (axis 0) | shrink:"
            " mesh [8, 4]->[1, 3] ring 4->3"
        ),
        "id": "27_1x1x1x1x32_bf16_i-dram_mesh1x3_efc6e4",
        "kernel_key": ["composite_all_gather(Linear)", "line3+", "Linear", "axis1", "dim_outer"],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 9,
            "sources": [
                (
                    "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:19 (_all_gather_hw) -> mo"
                    "dels/tt_dit/parallel/manager.py:926"
                ),
                ("models/tt_dit/models/vae/vae_ltx.py:1165 -> models/tt_dit/parallel/manager.py:92" "6"),
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_async",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 24, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal"
            "_topology (USE_TORUS_MODE unset); semaphores omitted. seq_ag_prefill: regather f"
            "ull seq per row | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1"
            ", 3] ring 4->3"
        ),
        "id": "28_1x1x8x32_bf16_i-dram_mesh1x3_43b61e",
        "kernel_key": ["composite_all_gather(Linear)", "line3+", "Linear", "axis1", "dim_second_last"],
        "covers": {
            "models": ["deepseek-v3-tg", "ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 40,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla2d.py:192",
                "models/demos/deepseek_v3/tt/model/row_batched_model.py:608",
                (
                    "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:21 (_all_gather_hw) -> mo"
                    "dels/tt_dit/parallel/manager.py:926"
                ),
                ("models/tt_dit/models/vae/vae_ltx.py:1167 -> models/tt_dit/parallel/manager.py:92" "6"),
                ("models/tt_dit/parallel/manager.py:925 (models/tt_dit/models/vae/vae_wan2_1.py:18" "8)"),
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_gather_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
