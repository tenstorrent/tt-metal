# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.indexer_score_dsa`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 8 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.indexer_score_dsa"

CASES = [
    {
        "op": "ttnn.experimental.indexer_score_dsa",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "key_compression_ratio": {"k": "lit", "v": 4},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; sparse"
            " chunk window t=32768 (sparse_ts ladder from galaxy_defaults; t+2048 also compil"
            "ed); t_local=1024; indexer 32 heads x 128 on local rows | shrink: Hi 32->2 Sq 64"
            "->64 T 8192->64 q/k_chunk 32/32 block 0 mesh [1, 1] -> 4 core(s) on 8x4 | outs c"
            "leared (shapes changed)"
        ),
        "id": "00_1x2x64x128_bf16_i-dram_d0530a",
        "kernel_key": [
            "IndexerScoreProgramFactory",
            ["flavour", "DSA"],
            ["G>1", False],
            ["block_pool", False],
            ["fuse_single", False],
            ["fused_stream_k", False],
            ["stream_heads", True],
            ["qk_col_batch>1", False],
            ["k_mcast@8x4", True],
            ["q_mcast@8x4", True],
            ["block_cyclic", False],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 8,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:select"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_indexer_score_dsa(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
