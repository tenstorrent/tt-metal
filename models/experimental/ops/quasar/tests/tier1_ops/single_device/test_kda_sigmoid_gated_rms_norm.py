# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.sigmoid_gated_rms_norm`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.sigmoid_gated_rms_norm"

CASES = [
    {
        "op": "ttnn.experimental.kda.sigmoid_gated_rms_norm",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 160],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-05},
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
            "output_dtype": {"k": "dtype", "v": "BFLOAT16"},
            "gate_column_offset": {"k": "lit", "v": 32},
        },
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile) | full call p"
            "er kda.py:456: weight = weights.norm [128] bf16 TILE (weights.py:252/:394); gate"
            " = projected [1,32,8336] (q+k+v 6144 | f_a 128 | g 2048 | beta 16), gate_column_"
            "offset 6272 (kda.py:414); eps 1e-5; output bf16 (tt/kda.py:651); L1 output (l1_w"
            "hen_it_fits) | shrink: B*H 16->1 (B 1, H 16), T 32->32 (1 row tile, 1 core) | me"
            "sh [8, 4] -> [1, 1] (single-device op; per-device shapes kept) | outs cleared (s"
            "hapes changed)"
        ),
        "id": "00_1x32x128_bf16_i-dram_b8da86",
        "kernel_key": ["SigmoidGatedRmsNormProgramFactory", ["in_fp32", False]],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 3,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/kda_prefill_tp.py:kda_prefill_tp",
                "models/demos/glm53_flash/tt/ttkda/kda.py:456",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_sigmoid_gated_rms_norm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
