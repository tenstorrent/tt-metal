# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.summarize_chunk_recurrence`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.summarize_chunk_recurrence"

CASES = [
    {
        "op": "ttnn.experimental.kda.summarize_chunk_recurrence",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": None,
        "outs": [],
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {
            "groups_per_head": {"k": "lit", "v": 1},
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
                    "math_fidelity": "HiFi4",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
        },
        "notes": (
            "hand-authored (audit): one-group-per-head summary of the SP prefix (recurrence.p"
            "y:474-482): 16 local heads x 1 chunk, K=V=128 prepare outputs (kd/q_decay/final_"
            "decay BF16 per KDA_PREP_OUTPUT_BF16_MASK; final_decay [BH,NC,K,1]), actual_start"
            "/actual_end replicated UINT32 scalars, memory KDA_OUTPUT_MEMORY_CONFIG (DRAM), c"
            "ompute preparation (HiFi4, fp32 dest acc); init default, no tail | SP path (ttkd"
            "a/kda.py: sequence_parallel_size = mesh extent 8 > 1 -> KDARecurrence._run_sp; l"
            "ocal_rows 32 -> 1 chunk -> summary_group_chunks 1 -> groups 1): the op binds sp_"
            "rank/sp_size (= 8) from the mesh as reader compile-time args (kda_factory_utils."
            "hpp chronology_workload) and actual_end makes derive_interval split the interval"
            " per rank, so the case runs multi-device with >=2 ranks on the SP axis || origin"
            "al: text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefil"
            "l T_pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 ove"
            "r cols (axis 1) | mesh normalized from [8, 4] (axis 0) | shrink: BH 16->1 (=grou"
            "ps_per_head), chunks 1->1, K=V 128->64 (2 core(s) on 8x4); mesh -> [1, 2] (SP 2)"
        ),
        "id": "00_1x1x32x64_f32_i-l1_mesh1x2_8c4a65",
        "kernel_key": [
            "RecurrentChunkScanProgramFactory",
            ["mode", "SUMMARY"],
            ["tail", False],
            ["init", True],
            ["emit_outputs", False],
            ["mcast_shared@8x4", True],
            ["late_on_writer@8x4", False],
            ["actual_end", True],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:474"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_summarize_chunk_recurrence(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
