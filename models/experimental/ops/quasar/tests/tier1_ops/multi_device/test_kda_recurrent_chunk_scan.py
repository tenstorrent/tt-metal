# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.recurrent_chunk_scan`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.recurrent_chunk_scan"

CASES = [
    {
        "op": "ttnn.experimental.kda.recurrent_chunk_scan",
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
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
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
                "shape": [1, 1, 128, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 1],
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
                "shape": [1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {
            "groups_per_head": {"k": "lit", "v": 1},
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
            "tail_entry_states": {
                "k": "t",
                "shape": [1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            "sequence_parallel_axis": {"k": "lit", "v": 1},
        },
        "notes": (
            "hand-authored (audit): chunk scan on the demo SP path (recurrence.py:212 via :53"
            "2): the prepare outputs (16 heads x 1 chunk, K=V=128, kd/q_decay/final_decay BF1"
            "6), group_entry_states = chain entry state, tail_entry_states = chain final carr"
            "y (FP32 [16,128,128], L1), groups_per_head 1, memory KDA_OUTPUT_MEMORY_CONFIG (D"
            "RAM), compute scan (HiFi2 scan_math_fidelity, fp32 dest acc), actual_start/actua"
            "l_end | SP path (ttkda/kda.py: sequence_parallel_size = mesh extent 8 > 1 -> KDA"
            "Recurrence._run_sp; local_rows 32 -> 1 chunk -> summary_group_chunks 1 -> groups"
            " 1): the op binds sp_rank/sp_size (= 8) from the mesh as reader compile-time arg"
            "s (kda_factory_utils.hpp chronology_workload) and actual_end makes derive_interv"
            "al split the interval per rank, so the case runs multi-device with >=2 ranks on "
            "the SP axis || original: text_demo questions_8-4users: max_seq_len 1024, 4 users"
            "/row x 8 rows; prefill T_pad=256 -> 32 rows per mesh row (sequence-parallel over"
            " DP axis 0), TP=4 over cols (axis 1) | mesh normalized from [8, 4] (axis 0) | sh"
            "rink: BH 16->1 (=groups_per_head), chunks 1->1, V 128->64 (2 core(s) on 8x4); me"
            "sh -> [1, 2] (SP 2)"
        ),
        "id": "00_1x1x32x64_f32_i-l1_mesh1x2_35b048",
        "kernel_key": [
            "RecurrentChunkScanProgramFactory",
            ["mode", "RECURRENT"],
            ["tail", False],
            ["init", True],
            ["emit_outputs", False],
            ["mcast_shared@8x4", True],
            ["late_on_writer@8x4", True],
            ["actual_end", True],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:212"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_recurrent_chunk_scan(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
