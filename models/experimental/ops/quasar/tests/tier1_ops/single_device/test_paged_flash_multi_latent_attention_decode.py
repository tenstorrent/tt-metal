# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.paged_flash_multi_latent_attention_decode`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 4 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.paged_flash_multi_latent_attention_decode"

CASES = [
    {
        "op": "ttnn.transformer.paged_flash_multi_latent_attention_decode",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 576], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table_tensor": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "cur_pos_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "head_dim_v": {"k": "lit", "v": 512},
            "scale": {"k": "lit", "v": 0.1352337788608801},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "exp_approx_mode": False,
                    "q_chunk_size": 0,
                    "k_chunk_size": 64,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 1 user, 32 q heads (>16 keeps full-tile Q; one [32,576] Q shard i"
            "s not local -> qremote), paged K [4 blocks x 32 x 576] (k_chunk 64), grid 2x1 so"
            " 2 cores share the head (intermediate-output reduction path); K bf8 -> BF16 (dec"
            "ode rejects MX on Quasar) || original: q_num_cores=min(bps*128, 70) | shrink: no"
            " smaller config found that preserves the key; kept original (fits 8x4)"
        ),
        "id": "00_1x1x32x576_bf16_hs-l1_01e9a3",
        "kernel_key": [
            "SdpaDecodeProgramFactory",
            "causal",
            "paged",
            "nomask",
            "nosink",
            "curposT",
            "ptI",
            "tileQ",
            "qSh",
            "outSh",
            "nosw",
            "noblockpad",
            "reuseK",
            "qremote",
            "fixedchunk",
            "fulltile",
            "intermed_out",
            "nokmcast",
            "nocap",
            "exp_exact",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2525"],
        },
    },
    {
        "op": "ttnn.transformer.paged_flash_multi_latent_attention_decode",
        "models": ["glm53-flash"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 4, 16, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "cur_pos_tensor": {
                "k": "t",
                "shape": [4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table_tensor": {
                "k": "t",
                "shape": [4, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {"k": "cfg", "kind": "SDPAProgramConfig", "fields": {"note": "_decode_sdpa_config(B)"}},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 16, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); dense MLA de"
            "code (all positions < DENSE_EXACT 2051 -> no sparse rows); GLM53_DSA_FUSED=0 -> "
            "non-fused path; q_lat transposed [1,B,H,L] | shrink: key not modeled for this re"
            "cord"
        ),
        "id": "01_1x4x16x512_bf16_i-dram_83dd62",
        "kernel_key": ["decode", "UNMODELED", "TypeError"],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/dsa.py:2281"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_paged_flash_multi_latent_attention_decode(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
