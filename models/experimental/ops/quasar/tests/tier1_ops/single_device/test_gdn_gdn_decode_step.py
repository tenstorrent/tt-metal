# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.gdn.gdn_decode_step`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
qwen3.6-27b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.gdn.gdn_decode_step"

CASES = [
    {
        "op": "ttnn.experimental.gdn.gdn_decode_step",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 772],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 128, 128],
                "dtype": "FLOAT32",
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
            {"k": "lit", "v": 2},
            {"k": "lit", "v": 1},
            {"k": "lit", "v": 128},
            {"k": "lit", "v": 128},
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "output_dtype": {"k": "dtype", "v": "BFLOAT16"},
            "conv_hist": {
                "k": "t",
                "shape": [8, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "conv_taps": {
                "k": "t",
                "shape": [2, 4, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "qkvz_dim": {"k": "lit", "v": 768},
            "fast_mode": {"k": "lit", "v": True},
            "fp32_state": {"k": "lit", "v": True},
            "state_page_idx": {
                "k": "t",
                "shape": [4, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 1 decode row; heads cut to Nv=2 value / Nk=1 key head (cores = nu"
            "m_value_heads = 2; model per-device is Nv=12/Nk=4), Dk=Dv=128 -> qkvzab q128+k12"
            "8+v256+z256 + a2 + b2 = 772, dt_bias/neg_exp_A [1,1,2] fp32, 2 state pages [2*2,"
            "128,128] fp32, conv history 2 pages x 3 x conv_dim 512, packed taps [2,4,32,32],"
            " fast_mode + fp32_state + paged (state_page_idx [1]) as tp.py:2117; no state_poo"
            "l2 || original: vLLM block-state GDN decode (_forward_decode_blocks); state layo"
            "ut unresolved || audit: paged conv_hist is the TILE bf16 page pool (validate che"
            "ck_tiled conv_hist, gdn_decode_step_device_operation.cpp:98; >= 4 pages :105): ["
            "8,1,32,32] = 4 history pages x Nv=2 (was ROW_MAJOR [2,3,512]); state_page_idx [2"
            "*Nv, >=B] = [4,1] UINT32 (validate :147; rows 0..Nv-1 state pages, Nv..2Nv-1 his"
            "tory pages, gdn_step_dataflow_helpers.hpp:85; was [1] INT32) | shrink: users 1->"
            "1; heads kept (qkv width couples Nk/Nv) -> 2 cores = num_value_heads | mesh [1, "
            "4] -> [1, 1] (single-device op; per-device shapes kept)"
        ),
        "id": "00_1x1x772_bf16_i-l1_adb5b3",
        "kernel_key": [
            "GdnDecodeStepProgramFactory",
            ["fast_mode", True],
            ["fp32_state", True],
            ["paged", True],
            ["state_pool2", False],
            ["hist_pool2", False],
            ["beta_fp32", True],
            ["g_fp32", True],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 1,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_gdn_gdn_decode_step(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
