# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.chunk_gated_delta_rule`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
qwen3.6-27b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.chunk_gated_delta_rule"

CASES = [
    {
        "op": "ttnn.transformer.chunk_gated_delta_rule",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 512, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 512, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 512, 2],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 512, 2],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_final_state": {"k": "lit", "v": True},
            "chunk_size": {"k": "lit", "v": 32},
            "output_head_major": {"k": "lit", "v": True},
            "program_config": {"k": "lit", "v": None},
            "eye": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "tril": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "ones": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "masks": {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "fused chunked delta rule; dtypes of beta/g assumed fp32 | shrink: H 4->1, HV 8->"
            "2, T 512->512, K/V 128/128->64/64 (~14 cores on 8x4) | mesh [1, 4] -> [1, 1] (si"
            "ngle-device op; per-device shapes kept) | outs cleared (shapes changed)"
        ),
        "id": "00_1x512x64_bf16_i-dram_032b5b",
        "kernel_key": [
            "ChunkGdnFusedProgramFactory@8x4",
            ["Ct", 1],
            ["qk_flat", True],
            ["v_flat", True],
            ["qk_norm", True],
            ["tinv", "HORNER"],
            ["unicast", True],
            ["posted", False],
            ["handoff_checks", False],
            ["host_ops", []],
        ],
        "covers": {
            "models": ["qwen3.6-35b-a3b"],
            "merged_calls": 3,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py"],
        },
    },
    {
        "op": "ttnn.transformer.chunk_gated_delta_rule",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "initial_state": {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_final_state": {"k": "lit", "v": True},
            "chunk_size": {"k": "lit", "v": 32},
            "output_head_major": {"k": "lit", "v": True},
            "program_config": {"k": "lit", "v": None},
            "eye": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "tril": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "ones": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "masks": {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "fused chunked delta rule; dtypes of beta/g assumed fp32 | shrink: H 4->1, HV 8->"
            "1, T 128->32, K/V 128/128->64/64 (~2 cores on 8x4) | mesh [1, 4] -> [1, 1] (sing"
            "le-device op; per-device shapes kept) | outs cleared (shapes changed)"
        ),
        "id": "01_1x32x64_bf16_i-dram_d3550c",
        "kernel_key": [
            "ChunkGdnPrep+ChunkGdnScan@8x4",
            ["Ct", 1],
            ["qk_flat", True],
            ["v_flat", True],
            ["qk_norm", True],
            ["tinv", "HORNER"],
            ["scan_mcast@8x4", True],
            ["host_ops", []],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 7,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_chunk_gated_delta_rule(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
