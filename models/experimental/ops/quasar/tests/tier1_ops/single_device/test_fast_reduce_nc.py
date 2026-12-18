# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.fast_reduce_nc`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 32 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gemma-4-26b-a4b, gpt-oss-120b, llama3.3-70b-galaxy, qwen3-32b-galaxy, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.fast_reduce_nc"

CASES = [
    {
        "op": "ttnn.experimental.fast_reduce_nc",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dims": {"k": "lit", "v": [0]},
            "output": {"k": "lit", "v": None},
            "compute_kernel_config": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": ("LM_HEAD all-reduce | shrink: shrunk; bfp->BFLOAT16 (op does not accept MX on Qua" "sar)"),
        "id": "00_2x1x1x32_bf16_i-dram_8345ce",
        "kernel_key": ["FastReduceNCProgramFactory", "reduce_nc.cpp", 1, "BFLOAT16", "I:DRAM"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gemma-4-26b-a4b",
                "gpt-oss-120b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 30,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2667",
                "models/demos/gemma4/tt/experts/decode.py:239",
                "models/demos/gemma4/tt/experts/prefill.py:252",
                "models/demos/gpt_oss/tt/experts/operations.py:66",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.fast_reduce_nc",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dims": {"k": "lit", "v": [1]},
            "output": {"k": "lit", "v": None},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x2x8x32_bf16_i-l1_bc67b5",
        "kernel_key": ["FastReduceNCProgramFactory", "reduce_nc.cpp", 1, "BFLOAT16", "I:L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2257"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fast_reduce_nc(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
