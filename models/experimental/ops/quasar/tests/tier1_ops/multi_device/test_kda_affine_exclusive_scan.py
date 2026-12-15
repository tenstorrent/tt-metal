# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.affine_exclusive_scan`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.affine_exclusive_scan"

CASES = [
    {
        "op": "ttnn.experimental.kda.affine_exclusive_scan",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": None,
        "outs": [],
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "local_rows": {"k": "lit", "v": 32},
            "tail_entry_states": {
                "k": "t",
                "shape": [1, 128, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            "actual_start": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "actual_end": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sequence_parallel_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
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
        },
        "notes": (
            "hand-authored (audit): SP grouped-path exclusive scan (recurrence.py:518-528): s"
            "ummaries = summarize_chunk_recurrence(tail=True) output [2 slots, 16 heads x 2 g"
            "roups, 128, 256] BF16 in KDA_DISTRIBUTED_PREFIX_MEMORY_CONFIG (DRAM), initial_st"
            "ate = chain local entry state, tail_entry_states = chain final carry (FP32 [16,1"
            "28,128], L1), groups_per_head 2, local_rows 1280 (40 chunks -> summary_group_chu"
            "nks 20 -> 2 groups), actual_start/actual_end, compute affine_prefix (HiFi2, fp32"
            " dest acc). NOT reached by questions_8-4users (32 local rows -> groups 1 -> chai"
            "n_affine_transforms only); every [8,4]-mesh call (SP grouped, or the row-local g"
            "rouped scan with summary_tail = mesh extent > 1) carries the tail slot, which va"
            "lidate requires when the SP axis has >1 device -> multi-device || original: text"
            "_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_pad="
            "256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over cols ("
            "axis 1) | mesh normalized from [8, 4] (axis 0) | shrink: BH 16->1, groups_per_he"
            "ad 2->1, local_rows->32 (1 core); mesh -> [1, 2] (SP 2)"
        ),
        "id": "00_2x1x128x256_bf16_i-dram_mesh1x2_4a4b78",
        "kernel_key": ["AffineExclusiveScanProgramFactory", ["tail", True], ["actual_end", True], ["summ_fp32", False]],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:518"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_affine_exclusive_scan(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
