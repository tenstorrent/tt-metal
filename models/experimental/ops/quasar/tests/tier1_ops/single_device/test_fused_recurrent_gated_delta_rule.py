# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.fused_recurrent_gated_delta_rule`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 11 statically extracted call(s) made by the tier-1 model tests of:
qwen3.6-27b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.fused_recurrent_gated_delta_rule"

CASES = [
    {
        "op": "ttnn.transformer.fused_recurrent_gated_delta_rule",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {"k": "lit", "v": None},
            "output_per_token_state": {"k": "lit", "v": False},
            "output_final_state": {"k": "lit", "v": True},
            "program_config": {"k": "cfg", "kind": "FusedRecurrentGdnProgramConfig", "fields": {"num_slices": 1}},
        },
        "outs": [],
        "notes": (
            "fp32 DRAM replicated inputs (H=DK=DV per test constants); state ring shape per d"
            "ocstring [T*BH,K,V] | audit: output_final_state True (ttnn_delta_rule_ops.py:635"
            ") | shrink: B 1->1, T 1->1, H 32->1, HV 32->1 (per_token=False) + program_config"
            " num_slices=1 -> 1 core | outs cleared (shapes changed)"
        ),
        "id": "00_1x1x1x128_f32_i-dram_18c7b5",
        "kernel_key": [
            "FusedRecurrentGatedDeltaRuleProgramFactory",
            ["per_token", False],
            ["ring", False],
            ["has_state", False],
            ["in_bf16", False],
            ["g_bf16", False],
            ["b_bf16", False],
            ["qk_l2norm", False],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 1,
            "sources": ["models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py:626"],
        },
    },
    {
        "op": "ttnn.transformer.fused_recurrent_gated_delta_rule",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_per_token_state": {"k": "lit", "v": False},
            "output_final_state": {"k": "lit", "v": True},
            "program_config": {"k": "cfg", "kind": "FusedRecurrentGdnProgramConfig", "fields": {"num_slices": 1}},
        },
        "outs": [],
        "notes": (
            "fp32 DRAM replicated inputs (H=DK=DV per test constants); state ring shape per d"
            "ocstring [T*BH,K,V] | audit: initial_state [32, 128, 128] -> [B,HV,K,V] [1, 32, "
            "128, 128] (non-ring validate: rank 4 [Bs>=B,HV,K,V], fused_recurrent_gated_delta"
            "_rule_device_operation.cpp:186-194; [T*BH,K,V] is the ring-mode shape); output_f"
            "inal_state True (ttnn_delta_rule_ops.py:635) | shrink: B 1->1, T 1->1, H 32->1, "
            "HV 32->1 (per_token=False) + program_config num_slices=1 -> 1 core | outs cleare"
            "d (shapes changed)"
        ),
        "id": "01_1x1x1x128_f32_i-dram_dc1614",
        "kernel_key": [
            "FusedRecurrentGatedDeltaRuleProgramFactory",
            ["per_token", False],
            ["ring", False],
            ["has_state", True],
            ["in_bf16", False],
            ["g_bf16", False],
            ["b_bf16", False],
            ["qk_l2norm", False],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 1,
            "sources": ["models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py:626"],
        },
    },
    {
        "op": "ttnn.transformer.fused_recurrent_gated_delta_rule",
        "models": ["qwen3.6-27b"],
        "phase": "spec_verify",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_per_token_state": {"k": "lit", "v": True},
            "output_final_state": {"k": "lit", "v": True},
            "program_config": {"k": "cfg", "kind": "FusedRecurrentGdnProgramConfig", "fields": {"num_slices": 1}},
        },
        "outs": [],
        "notes": (
            "fp32 DRAM replicated inputs (H=DK=DV per test constants); state ring shape per d"
            "ocstring [T*BH,K,V] | audit: initial_state [128, 128, 128] -> [B,HV,K,V] [1, 32,"
            " 128, 128] (non-ring validate: rank 4 [Bs>=B,HV,K,V], fused_recurrent_gated_delt"
            "a_rule_device_operation.cpp:186-194; [T*BH,K,V] is the ring-mode shape); output_"
            "final_state True (ttnn_delta_rule_ops.py:635) | shrink: B 1->1, T 4->1, H 32->1,"
            " HV 32->1 (per_token=True) + program_config num_slices=1 -> 1 core | outs cleare"
            "d (shapes changed)"
        ),
        "id": "02_1x1x1x128_f32_i-dram_145884",
        "kernel_key": [
            "FusedRecurrentGatedDeltaRuleProgramFactory",
            ["per_token", True],
            ["ring", False],
            ["has_state", True],
            ["in_bf16", False],
            ["g_bf16", False],
            ["b_bf16", False],
            ["qk_l2norm", False],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 7,
            "sources": ["models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py:626"],
        },
    },
    {
        "op": "ttnn.transformer.fused_recurrent_gated_delta_rule",
        "models": ["qwen3.6-27b"],
        "phase": "spec_verify",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {
                "k": "t",
                "shape": [1, 128, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_per_token_state": {"k": "lit", "v": True},
            "initial_state_block_idx": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_final_state": {"k": "lit", "v": True},
            "program_config": {"k": "cfg", "kind": "FusedRecurrentGdnProgramConfig", "fields": {"num_slices": 1}},
        },
        "outs": [],
        "notes": (
            "forward_verify_recurrent ring mode; K (draft len) assumed 3 (test_spec_batched B"
            "=8 K=3; single-user K default unverified) | audit: output_final_state True (ttnn"
            "_delta_rule_ops.py:635) | shrink: B 1->1, T 4->1, H 12->1, HV 12->1 (per_token=T"
            "rue) + program_config num_slices=1 -> 1 core | mesh [1, 4] -> [1, 1] (single-dev"
            "ice op; per-device shapes kept) | outs cleared (shapes changed)"
        ),
        "id": "03_1x1x1x128_f32_i-dram_722603",
        "kernel_key": [
            "FusedRecurrentGatedDeltaRuleProgramFactory",
            ["per_token", True],
            ["ring", True],
            ["has_state", True],
            ["in_bf16", False],
            ["g_bf16", False],
            ["b_bf16", False],
            ["qk_l2norm", False],
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 2,
            "sources": [
                "models/demos/blackhole/qwen36/tt/gdn/tp.py:2410",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py:626",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fused_recurrent_gated_delta_rule(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
