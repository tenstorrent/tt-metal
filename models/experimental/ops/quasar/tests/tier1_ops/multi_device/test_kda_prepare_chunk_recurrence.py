# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.prepare_chunk_recurrence`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.prepare_chunk_recurrence"

CASES = [
    {
        "op": "ttnn.experimental.kda.prepare_chunk_recurrence",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": None,
        "outs": [],
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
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
            "output_bf16_mask": {"k": "lit", "v": 38},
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
            "beta_logits_column_offset": {"k": "lit", "v": 32},
        },
        "notes": (
            "hand-authored (audit): chunk preparation on the demo SP path (recurrence.py:127-"
            "142): q/k/v = qkv_causal_conv1d_silu_with_carry outputs [1,32,2048] BF16 L1, g ="
            " decay gate [1,32,2048] BF16 (L1), beta = the fused projection [1,32,8336] BF16 "
            "with beta_logits_column_offset 8320 (kda.py:417: q+k+v 6144 + f_a 128 + g 2048),"
            " 16 heads, output_bf16_mask 0x26 (KDA_PREP_OUTPUT_BF16_MASK), memory L1 (l1_when"
            "_it_fits), compute preparation (HiFi4, fp32 dest acc), actual_start/actual_end; "
            "gate_scale (gate_lower_bound, a value-only define) omitted | SP path (ttkda/kda."
            "py: sequence_parallel_size = mesh extent 8 > 1 -> KDARecurrence._run_sp; local_r"
            "ows 32 -> 1 chunk -> summary_group_chunks 1 -> groups 1): the op binds sp_rank/s"
            "p_size (= 8) from the mesh as reader compile-time args (kda_factory_utils.hpp ch"
            "ronology_workload) and actual_end makes derive_interval split the interval per r"
            "ank, so the case runs multi-device with >=2 ranks on the SP axis || original: te"
            "xt_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_pa"
            "d=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over cols"
            " (axis 1) | mesh normalized from [8, 4] (axis 0) | shrink: heads 16->1, T 32->32"
            " (1 work item, 1 core); mesh -> [1, 2] (SP 2)"
        ),
        "id": "00_1x32x128_bf16_i-l1_mesh1x2_fb3cdc",
        "kernel_key": ["PrepareChunkRecurrenceProgramFactory", ["actual_start", True], ["actual_end", True]],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:127"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_prepare_chunk_recurrence(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
