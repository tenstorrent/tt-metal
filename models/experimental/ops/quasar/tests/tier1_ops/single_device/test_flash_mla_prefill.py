# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.flash_mla_prefill`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.flash_mla_prefill"

CASES = [
    {
        "op": "ttnn.transformer.flash_mla_prefill",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "head_dim_v": {"k": "lit", "v": 512},
            "scale": {"k": "lit", "v": 0.1352337788608801},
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
            "attn_mask": {"k": "lit", "v": None},
            "is_causal": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "K_CHUNK_SIZE env default 64; yarn mscale applied to scale | shrink: block-float "
            "-> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for paged cache tensors)"
        ),
        "id": "00_1x1x32x576_bf16_i-dram_87f477",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=absent(mla_kv_overlap)",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:1667"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_flash_mla_prefill(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
