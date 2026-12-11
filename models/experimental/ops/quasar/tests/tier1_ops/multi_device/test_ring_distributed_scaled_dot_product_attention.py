# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.ring_distributed_scaled_dot_product_attention`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 4 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.ring_distributed_scaled_dot_product_attention"

CASES = [
    {
        "op": "ttnn.transformer.ring_distributed_scaled_dot_product_attention",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 2, "ring_size": 2},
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
            "ring_size": {"k": "lit", "v": 2},
            "scale": {"k": "lit", "v": 0.08838834764831845},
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
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "exp_approx_mode": False,
                    "q_chunk_size": 32,
                    "k_chunk_size": 64,
                },
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: ring_size 4 kept (mesh/ccl unchanged); S=256 is the minimum (S/32"
            " >= 2*ring_size; per-device 2 chunks of 32 = q_chunk), 2 q heads / 1 kv head (GQ"
            "A kept), grid 2x1; bf8 -> BF16 (op rejects MX) || original: ring-distributed cau"
            "sal SDPA across the 4 columns (each device computes 2 balanced q-chunks); SDPA g"
            "rid assumed (7,10) [S=2048, use_prefetcher=True] | shrink: ring_size 4 -> 2, mes"
            "h [8, 4] -> [1, 2], seq 256 -> 128 (same chunks per device)"
        ),
        "id": "00_1x2x128x128_bf16_i-dram_mesh1x2_ec5497",
        "kernel_key": ["RingDistributedSDPAProgramFactory", "multi_device(see CCL inventory)"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 4,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_ring_distributed_scaled_dot_product_attention(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
