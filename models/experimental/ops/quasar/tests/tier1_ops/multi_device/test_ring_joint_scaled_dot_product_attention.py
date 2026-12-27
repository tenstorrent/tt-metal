# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.ring_joint_scaled_dot_product_attention`` (multi-device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 121 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.ring_joint_scaled_dot_product_attention"

CASES = [
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 1024},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 128,
                    "k_chunk_size": 512,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "ccl_core_grid_offset": {"k": "lit", "v": [0, 1]},
            "persistent_output_buffer_k": {"k": "lit", "v": "ping-pong"},
            "persistent_output_buffer_v": {"k": "lit", "v": "ping-pong"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 512, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "use_ring_attention = whole tiles per device & ccl_manager present (always true h"
            "ere); ring_size=sp factor | mesh normalized from [2, 4] (axis 0) | shrink: mesh "
            "[4, 2]->[1, 2] ring 2->2; per-device shapes kept (coupled op) | shrink: compute "
            "grid + CCL worker offset placed inside 8x4 | shrink: coupled per-device shapes c"
            "ut (H=2 N_local=512 L=128 D=128)"
        ),
        "id": "00_1x2x512x128_bf16_i-dram_mesh1x2_909695",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Linear",
            "line2",
            "axis1",
            "replicated_joint",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
        ],
        "covers": {
            "models": [
                "dit-common",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "wan-2.2-t2v",
            ],
            "merged_calls": 74,
            "sources": [
                "models/tt_dit/blocks/attention.py:295",
                "models/tt_dit/blocks/attention_opt.py:631",
                "models/tt_dit/models/transformers/wan2_2/attention_wan.py:449",
                "models/tt_dit/tests/unit/test_ring_joint_attention.py",
            ],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 1, 64, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [4, 1, 64, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": None},
            {"k": "lit", "v": None},
            {"k": "lit", "v": None},
        ],
        "kwargs": {
            "persistent_output_buffer_k": {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer_v": {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 192},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 128,
                    "k_chunk_size": 512,
                    "exp_approx_mode": False,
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
            "dim": {"k": "lit", "v": 2},
            "multi_device_global_semaphore": {"k": "lit", "v": "ccl_manager.ring_attention_ccl_semaphore_handles"},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "ccl_core_grid_offset": {"k": "lit", "v": [1, 0]},
            "use_column_major_ccl": {"k": "lit", "v": True},
            "is_causal": {"k": "lit", "v": True},
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "is_balanced": {"k": "lit", "v": False},
            "kv_cache_num_layers": {"k": "lit", "v": 2},
            "kv_cache_layer_idx": {"k": "lit", "v": 1},
            "kv_cache_batch_idx": {"k": "lit", "v": 0},
            "kv_actual_isl": {"k": "lit", "v": 256},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "SP=8 ring-joint GQA SDPA; grid (grid.x-1, grid.y) assumes 12x10 BH worker grid -"
            "> (11,10), ccl_core_grid_offset (11,0); persistent K/V ring-gather buffers (head"
            "s on TP cols); dense_sp_attention cache-read (write_chunk=True) | runtime scalar"
            "s collapsed (lit shows first value; values seen: kv_cache_batch_idx=[0, 1]) | me"
            "sh normalized from [8, 4] (axis 0) | shrink: mesh [4, 8]->[1, 3] ring 8->3; bfp-"
            ">MXFP8_E4M3 (MX acceptance of this op not verified on device); per-device shapes"
            " kept (coupled op) | shrink: compute grid + CCL worker offset placed inside 8x4"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "01_1x16x32x128_bf16_i-dram_mesh1x3_9710f4",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Linear",
            "line3+",
            "axis1",
            "no_joint",
            "causal",
            "-",
            "-",
            "-",
            "-",
            "-",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 16,
            "sources": [
                "models/demos/minimax_m3/tests/unit/test_ring_joint_sp_vs_ref.py:99",
                "models/demos/minimax_m3/tt/attention/dense_sp.py:150",
                "models/demos/minimax_m3/tt/attention/dense_sp.py:88",
            ],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["ltx-2.3"],
        "phase": "unit",
        "mesh": {"shape": [1, 3], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 96},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 128,
                    "k_chunk_size": 512,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "ccl_core_grid_offset": {"k": "lit", "v": [1, 0]},
            "use_column_major_ccl": {"k": "lit", "v": True},
            "persistent_output_buffer_k": {"k": "lit", "v": "ping-pong persistent"},
            "persistent_output_buffer_v": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "[self_v] logical_n=N_real (256); _ring_pc_by_n keyed on padded N never hits sinc"
            "e callers pass N_real -> mesh default chunk | shrink: mesh [4, 8]->[1, 3] ring 8"
            "->3; per-device shapes kept (coupled op) | shrink: compute grid + CCL worker off"
            "set placed inside 8x4"
        ),
        "id": "02_1x8x32x128_bf16_i-dram_mesh1x3_87a125",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Linear",
            "line3+",
            "axis1",
            "replicated_joint",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
        ],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 3,
            "sources": [
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:744",
                "models/tt_dit/models/transformers/wan2_2/attention_wan.py:449",
            ],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["ltx-2.3-pro-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 192},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 128,
                    "k_chunk_size": 512,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "ccl_core_grid_offset": {"k": "lit", "v": [1, 0]},
            "use_column_major_ccl": {"k": "lit", "v": True},
            "persistent_output_buffer_k": {"k": "lit", "v": "ping-pong persistent"},
            "persistent_output_buffer_v": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 64, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "[self_v] logical_n=N_real (384); _ring_pc_by_n keyed on padded N never hits sinc"
            "e callers pass N_real -> mesh default chunk | shrink: mesh [4, 8]->[1, 4] ring 8"
            "->4; per-device shapes kept (coupled op) | shrink: compute grid + CCL worker off"
            "set placed inside 8x4"
        ),
        "id": "03_1x8x64x128_bf16_i-dram_mesh1x4_a87d69",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Ring",
            "ring_even",
            "axis1",
            "replicated_joint",
            "-",
            "-",
            "-",
            "-",
            "-",
            "split_forwarding",
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 20,
            "sources": [
                "models/tt_dit/blocks/attention_opt.py:631",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:744",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:725",
                "models/tt_dit/models/transformers/transformer_ideogram4.py:578",
                "models/tt_dit/models/transformers/wan2_2/attention_wan.py:449",
            ],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 14, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 256,
                    "k_chunk_size": 256,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "ccl_core_grid_offset": {"k": "lit", "v": [1, 0]},
            "use_column_major_ccl": {"k": "lit", "v": True},
            "dynamic_local_n": {"k": "lit", "v": True},
            "persistent_output_buffer_k": {"k": "lit", "v": "ping-pong persistent"},
            "persistent_output_buffer_v": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 14, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 0, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 14, 256, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "[h3 model] ring joint SDPA (sp8: exp-ring op only at sp=32) | [h3 block] ring jo"
            "int SDPA (sp8: exp-ring op only at sp=32) | shrink: mesh [4, 8]->[1, 4] ring 8->"
            "4; per-device shapes kept (coupled op) | shrink: compute grid + CCL worker offse"
            "t placed inside 8x4"
        ),
        "id": "04_1x14x256x128_bf16_i-dram_mesh1x4_ac3aae",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Ring",
            "ring_even",
            "axis1",
            "replicated_joint",
            "-",
            "-",
            "-",
            "-",
            "dynamic_n",
            "split_forwarding",
        ],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:725"],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["ltx-2.3-pro-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 192},
            "is_cross": {"k": "lit", "v": True},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 32,
                    "k_chunk_size": 512,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "ccl_core_grid_offset": {"k": "lit", "v": [1, 0]},
            "use_column_major_ccl": {"k": "lit", "v": True},
            "persistent_output_buffer_k": {"k": "lit", "v": "ping-pong persistent"},
            "persistent_output_buffer_v": {"k": "lit", "v": "ping-pong persistent"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 0, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 8, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "[v2a] V2A cross ring SDPA (K/V SP-sharded video, fused gather) | shrink: mesh [4"
            ", 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op) | shrink: compute gr"
            "id + CCL worker offset placed inside 8x4"
        ),
        "id": "05_1x8x32x64_bf16_i-dram_mesh1x4_f0b751",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Ring",
            "ring_even",
            "axis1",
            "replicated_joint",
            "-",
            "-",
            "cross",
            "-",
            "-",
            "split_forwarding",
        ],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/models/transformers/ltx/attention_ltx.py:803"],
        },
    },
    {
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 6, 1024, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 1024, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 1024, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "joint_strategy": {"k": "lit", "v": "rear"},
            "logical_n": {"k": "lit", "v": 4096},
            "logical_l": {"k": "lit", "v": 512},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 128,
                    "k_chunk_size": 256,
                    "exp_approx_mode": False,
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
            "dim": {"k": "lit", "v": 2},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "ccl_core_grid_offset": {"k": "lit", "v": [0, 1]},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 6, 1024, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 6, 1024, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "get_ring_sdpa_program_config: chunk sizes from ring_sdpa_chunk_size_map keyed by"
            " logical length | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1"
            ", 4] ring 4->4; per-device shapes kept (coupled op) | shrink: compute grid + CCL"
            " worker offset placed inside 8x4"
        ),
        "id": "06_1x6x1024x128_bf16_i-dram_mesh1x4_38e588",
        "kernel_key": [
            "RingJointSDPAMeshWorkloadFactory",
            "Ring",
            "ring_even",
            "axis1",
            "sharded_joint",
            "-",
            "-",
            "-",
            "-",
            "-",
            "split_forwarding",
        ],
        "covers": {
            "models": ["flux.2-dev"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/blocks/attention_opt.py:631"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_ring_joint_scaled_dot_product_attention(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
