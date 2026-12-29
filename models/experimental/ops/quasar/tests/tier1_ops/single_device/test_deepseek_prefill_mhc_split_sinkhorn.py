# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 24],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [8, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 4},
            {"k": "lit", "v": 20},
            {"k": "lit", "v": 1e-06},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "hand-authored: mixes [1,1,64,24] fp32 (2 token tiles, n=4 -> n*(n+2)=24 cols) as"
            " the model's C_l=64 bucket, consts = exactly 8 fp32 tiles (validate), 20 sinkhor"
            "n iters, eps 1e-6 || original: bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_"
            "PREFILL_BUCKETS=2048,8192 from galaxy_defaults; compiled+captured at warmup, rep"
            "layed per prefill chunk; outputs pre [..,4]/post [..,4]/comb [..,16]; consts = s"
            "cale+bias tensor (shape inferred); mhc pre/post mix itself = generic_op (_mhc_mi"
            "x) | shrink: T=64 (2 token tiles, 2 cores); MHC_MAX_CORES env pins 1 core"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op>"
        ),
        "id": "00_1x1x64x24_f32_i-dram_a3ce75",
        "kernel_key": ["MhcSplitSinkhornProgramFactory", "interleaved"],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 3,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mhc_coeffs"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_mhc_split_sinkhorn(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
