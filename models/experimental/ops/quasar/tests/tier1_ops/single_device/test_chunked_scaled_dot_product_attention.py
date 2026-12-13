# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.chunked_scaled_dot_product_attention`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.chunked_scaled_dot_product_attention"

CASES = [
    {
        "op": "ttnn.transformer.chunked_scaled_dot_product_attention",
        "models": ["tt-transformers-common"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor_q": {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "input_tensor_k": {
                "k": "t",
                "shape": [8, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "input_tensor_v": {
                "k": "t",
                "shape": [8, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 8],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "chunk_start_idx": {"k": "lit", "v": 0},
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
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 4096, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "chunked prefill: 2 chunks of 4096 (chunk_page_table [1,64]) | chunked prefill, c"
            "hunk 4096 | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3"
            " only for paged cache tensors)"
        ),
        "id": "00_1x2x32x64_bf16_i-dram_aa80cd",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            ["chunked", "legacy"],
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:627"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_chunked_scaled_dot_product_attention(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
