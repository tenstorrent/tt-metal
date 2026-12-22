# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.update_padded_kv_cache`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 30 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.update_padded_kv_cache"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.update_padded_kv_cache",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [4, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "slot_idx": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "kv_actual_global": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "layer_idx": {"k": "lit", "v": 1},
            "num_layers": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 0},
        },
        "outs": [],
        "notes": (
            "trace-safe form: slot / kv_actual as 1-element uint32 RM DRAM device scalars; ca"
            "che = ND_SHARDED DRAM, shard [1,1,32,128] over 8 DRAM-bank cores ROUND_ROBIN_1D "
            "(allocate_kv_caches / init_kvpe_cache) | shrink: input seq 32, cache seq 64 over"
            " 2 DRAM banks, 1x1 mesh (block-cyclic sp=1); kv_actual_global=0, slot_idx/layer_"
            "idx < cache dim0; tp_axis (if set) degenerates to tp_factor=1 | dtype BFLOAT8_B "
            "-> BFLOAT16 (Quasar has no block-float; validate accepts BFLOAT16, not MX) | mer"
            "ge: leftover block-float -> BFLOAT16"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673)"
        ),
        "id": "00_4x1x64x128_bf16_nd-dram_6aa158",
        "kernel_key": [
            "MeshWorkloadFactory",
            "HasMeta",
            "no_valid",
            "plain",
            "cache_TILE",
            "full_input",
            "cache_sharded",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/attention/dense_sp.py:78"],
        },
    },
    {
        "op": "ttnn.experimental.deepseek_prefill.update_padded_kv_cache",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "slot_idx": {"k": "lit", "v": 0},
            "layer_idx": {"k": "lit", "v": 0},
            "num_layers": {"k": "lit", "v": 1},
            "kv_actual_global": {"k": "lit", "v": 0},
            "cluster_axis": {"k": "lit", "v": 0},
        },
        "outs": [],
        "notes": (
            "in-place SP block-cyclic chunk write (multi-device-aware via cluster_axis coord,"
            " no CCL); cache = ND_SHARDED DRAM, shard [1,1,32,128] over 8 DRAM-bank cores ROU"
            "ND_ROBIN_1D (allocate_kv_caches / init_kvpe_cache) | runtime scalars collapsed ("
            "lit shows first value; values seen: kv_actual_global=[0, 256]) | shrink: input s"
            "eq 32, cache seq 64 over 2 DRAM banks, 1x1 mesh (block-cyclic sp=1); kv_actual_g"
            "lobal=0, slot_idx/layer_idx < cache dim0; tp_axis (if set) degenerates to tp_fac"
            "tor=1 | dtype BFLOAT8_B -> BFLOAT16 (Quasar has no block-float; validate accepts"
            " BFLOAT16, not MX) | merge: leftover block-float -> BFLOAT16"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673)"
        ),
        "id": "01_1x1x64x128_bf16_nd-dram_6a7ee3",
        "kernel_key": [
            "MeshWorkloadFactory",
            "scalar_slot",
            "no_valid",
            "plain",
            "cache_TILE",
            "full_input",
            "cache_sharded",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 28,
            "sources": [
                "models/demos/minimax_m3/tests/unit/test_kv_cache_gqa_sp_vs_ref.py:70",
                "models/demos/minimax_m3/tests/unit/test_ring_joint_cache_read_sp_vs_ref.py:110",
                "models/demos/minimax_m3/tt/attention/dense_sp.py:78",
                "models/demos/minimax_m3/tt/attention/kv_cache.py:182",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_update_padded_kv_cache(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
