# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.unified_routed_expert_moe`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.unified_routed_expert_moe"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.unified_routed_expert_moe",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [256, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 4],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
        ],
        "kwargs": {
            "max_dispatched_tokens_per_expert": {"k": "lit", "v": 32},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "activation": {"k": "lit", "v": "RoutedExpertActivation.SwiGluOai"},
            "gate_biases": {"k": "lit", "v": None},
            "up_biases": {"k": "lit", "v": None},
            "down_biases": {"k": "lit", "v": None},
            "min_active_tokens": {"k": "lit", "v": 0},
        },
        "outs": [],
        "notes": (
            "hand-authored: ROW_MAJOR bf16 dispatched buffer [256,64] (fused tilize path), 4 "
            "local experts x gate/up [64,64] + down [64,64] (bf8 -> BF16), region offsets/cou"
            "nts [1,128] UINT32, idx table [1,4], 32 tokens/expert (m_tiles 1), LoFi/no fp32 "
            "dest (validate), MiniMax clamped swigluoai = SwiGluOai. NOTE the op allocates it"
            "s output as a bf8 TILE tensor internally (unified_routed_expert_ffn.cpp:82) -> n"
            "ot runnable on Quasar as is || original: BH fused composite routed-expert path ("
            "expert_weight_dtype bf8 -> hybrid threshold None); 4 local experts x (w1,w3,w2) "
            "bf8; exact weight tensor layout not derived | shrink: not attempted (bf8-only fu"
            "sed expert FFN, unreachable on Quasar; shapes coupled to max_dispatched_tokens_p"
            "er_expert) | merge: leftover block-float -> BFLOAT16"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); also BFLOAT8_B-only (x / output / weights) -> unr"
            "eachable on Quasar"
        ),
        "id": "00_256x64_bf16_i-dram_fab28a",
        "kernel_key": [
            "UnifiedRoutedExpertFfnProgramFactory",
            "x_RM",
            "SwiGluOai",
            "no_bias",
            "out_tile",
            "x_dense",
            "weights_normal",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_routed_expert.py:771"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_unified_routed_expert_moe(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
