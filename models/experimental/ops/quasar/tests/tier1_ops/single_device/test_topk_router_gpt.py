# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.topk_router_gpt`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.topk_router_gpt"

CASES = [
    {
        "op": "ttnn.experimental.topk_router_gpt",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 2880],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight_tensor": {
                "k": "t",
                "shape": [2880, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "k": {"k": "lit", "v": 4},
            "num_experts": {"k": "lit", "v": 128},
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "notes": (
            "WH fused matmul+topk+softmax (use_fused_op: 128 experts, not Blackhole, 32 token"
            "s, throughput experts); outputs L1 RM per topk_router_gpt_device_operation.cpp |"
            " shrink: shapes kept (B<=32 is one tile row; num_experts must be 128; hidden K-s"
            "plit across DRAM-bank senders not reduced); always uses 8 (BH) / 12 (WH) DRAM-ba"
            "nk cores"
        ),
        "quasar_status": (
            "Metal 2.0 host, but needs >= 8 DRAM-bank-aligned worker cores (topk_router_gpt_p"
            "rogram_factory.cpp:99-106); Quasar (tt-sim soc quasar_32_arch_ttsim.yaml) has 2 "
            "DRAM channels -> TT_FATAL"
        ),
        "id": "00_32x2880_bf16_i-dram_9a1b6e",
        "kernel_key": ["TopkRouterGptProgramFactory", "cores_per_group=3"],
        "covers": {"models": ["gpt-oss-120b"], "merged_calls": 3, "sources": ["models/demos/gpt_oss/tt/topk.py:459"]},
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_topk_router_gpt(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
