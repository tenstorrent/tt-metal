# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.recurrent_chunk_scan`` (single device).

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
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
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
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "tail_entry_states": {
                "k": "t",
                "shape": [1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "groups_per_head": {"k": "lit", "v": 1},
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
        "outs": [],
        "notes": (
            "hand-authored: the model's own per-chip geometry, already small: 2 heads x 2 chu"
            "nks of 32 rows (C_l=64), K=V=128 fp32 prepare outputs + group entry states [2,12"
            "8,128]; groups_per_head 1 || original: bucket C=2048 (C_l=64 rows/chip, mode sp)"
            "; GLM53_PREFILL_BUCKETS=2048,8192 from galaxy_defaults; compiled+captured at war"
            "mup, replayed per prefill chunk; state0 read from slot (fp32 [2,128,128]) || buc"
            "ket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from ga"
            "laxy_defaults; compiled+captured at warmup, replayed per prefill chunk; state0 r"
            "ead from slot (fp32 [2,128,128]) || audit: + required kw-only actual_start (kda."
            "zero_u32) and tail_entry_states (state0), memory_config DRAM, compute_kernel_con"
            "fig kda.ckc_fp32 (HiFi4, fp32 dest acc) per prefill_tp.py:4591; final_decay [BH,"
            "NC,K,1] (was [..,32,128], rejected by validate check_shape). Single-device is th"
            "is path: autoports runs every chip as its own whole chunk (actual_start 0, no ac"
            "tual_end, prefill_tp.py:1796), so the derived chronology is the same on every ra"
            "nk whatever the mesh extent | shrink: BH 2->1 (=groups_per_head), chunks 2->1, V"
            " 128->64 (2 core(s) on 8x4) | mesh [8, 4] -> [1, 1] (single-device op; per-devic"
            "e shapes kept)"
        ),
        "id": "00_1x1x32x64_f32_i-dram_d1a134",
        "kernel_key": [
            "RecurrentChunkScanProgramFactory",
            ["mode", "RECURRENT"],
            ["tail", False],
            ["init", True],
            ["emit_outputs", False],
            ["mcast_shared@8x4", True],
            ["late_on_writer@8x4", True],
            ["actual_end", False],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/kda_prefill_tp.py:kda_prefill_tp"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_recurrent_chunk_scan(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
