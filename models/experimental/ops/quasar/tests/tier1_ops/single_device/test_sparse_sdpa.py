# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.sparse_sdpa`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 8 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.sparse_sdpa"

CASES = [
    {
        "op": "ttnn.transformer.sparse_sdpa",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 512, 512],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 512},
        ],
        "kwargs": {
            "kv_format": {"k": "lit", "v": "SparseKVFormat.BF16"},
            "scale": {"k": "lit", "v": 0.0625},
            "k_chunk_size": {"k": "lit", "v": 256},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 64, 512],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; sparse"
            " chunk window t=32768 (sparse_ts ladder from galaxy_defaults; t+2048 also compil"
            "ed); t_local=1024; 2048 topk + 256 local-window ids | shrink: kv cache T -> 512;"
            " index values must be < T | shrink: q rows/heads, TOPK (n_chunks>1 kept) and kv "
            "T reduced; split-K plan side preserved"
        ),
        "id": "00_1x32x32x512_bf16_i-dram_ec2c98",
        "kernel_key": [
            "SparseSDPAProgramFactory",
            "kv_format=BF16",
            "nosink",
            "dense_cache",
            "no_cbi",
            "kv=BFLOAT16",
            "q=BFLOAT16",
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 8,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_sparse_sdpa"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sparse_sdpa(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
