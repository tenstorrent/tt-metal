# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.sparse_ring_sdpa`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
minimax-h3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.sparse_ring_sdpa"

CASES = [
    {
        "op": "ttnn.transformer.sparse_ring_sdpa",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "args": [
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
            "logical_n": {"k": "lit", "v": 512},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 2],
                    "q_chunk_size": 64,
                    "k_chunk_size": 128,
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
            "persistent_output_buffer_k": {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer_v": {
                "k": "t",
                "shape": [1, 2, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "block_mask": {
                "k": "t",
                "shape": [1, 2, 32, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "block_counts": {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "[h3 vsa sparse] VSA block-sparse ring SDPA (q_chunk=VSA_TILE_TOKENS=64) | block_"
            "mask [1,H,nb_pad,ring*nb_pad] / block_counts [1,1,1,ring*nb_pad] uint32 RM (vsa_"
            "prepass.py:16-19, nb_pad=round_up(ceil(N_local/64),32)); args 3-5 were block_mas"
            "k/pooled_k/pooled_v slots (kept-blocks-only: no pooled); persistent K/V = gather"
            "ed [1,H,ring*N_local,D] (ccl_manager.get_ag_ping_pong_buffer) | shrink: mesh [4,"
            " 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op) | shrink: sparse_ring"
            "_sdpa shapes -> H=2 N_local=128 (block_mask/counts/gathered K,V/logical_n rescal"
            "ed) | shrink: compute grid + CCL worker offset placed inside 8x4"
        ),
        "id": "00_1x2x128x128_bf16_i-dram_mesh1x4_843ce5",
        "kernel_key": ["SparseRingSDPAMeshWorkloadFactory", "Ring", "ring_even", "axis1", "split_forwarding", "remote"],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:563"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sparse_ring_sdpa(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
