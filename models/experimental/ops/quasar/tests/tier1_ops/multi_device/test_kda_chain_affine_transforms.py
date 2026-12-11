# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.chain_affine_transforms`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.chain_affine_transforms"

CASES = [
    {
        "op": "ttnn.experimental.kda.chain_affine_transforms",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": None,
        "outs": [],
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 128, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "actual_start": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "local_rows": {"k": "lit", "v": 32},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
            "sequence_parallel_axis": {"k": "lit", "v": 1},
        },
        "notes": (
            "hand-authored (audit): distributed_prefix chain (recurrence.py:291-349): all_gat"
            "her (dim 0, SP axis) of the per-rank packed [E|B] summaries -> transforms [P=8 r"
            "anks, 16 heads, K=128, K+V=256] BF16 (summarize_chunk_recurrence output dtype; v"
            "alidate requires BFLOAT16 transforms), initial_state FP32 [16,128,128], local_ro"
            "ws 32, memory l1_when_it_fits -> L1, compute affine_prefix (HiFi2 affine_prefix_"
            "math_fidelity, fp32 dest acc) | validate: transforms.shape[0] == mesh extent on "
            "sequence_parallel_axis; the reader loops over sp_size ranks from first_rank -> m"
            "ulti-device, P = SP extent || original: text_demo questions_8-4users: max_seq_le"
            "n 1024, 4 users/row x 8 rows; prefill T_pad=256 -> 32 rows per mesh row (sequenc"
            "e-parallel over DP axis 0), TP=4 over cols (axis 1) | mesh normalized from [8, 4"
            "] (axis 0) | shrink: BH 16->1, V 128->64 (2 core(s) on 8x4), P 8->2 (mesh [1, 2]"
            ")"
        ),
        "id": "00_2x1x128x192_bf16_i-l1_mesh1x2_7fbb2e",
        "kernel_key": ["ChainAffineTransformsProgramFactory", ["mcast_shared@8x4", True], ["sp>1", True]],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:341"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_chain_affine_transforms(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
