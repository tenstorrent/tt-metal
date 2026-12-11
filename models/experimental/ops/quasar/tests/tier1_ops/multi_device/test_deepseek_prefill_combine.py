# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.combine`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.combine"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.combine",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": None, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 512, 3],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dispatch_group_size": {"k": "lit", "v": 3},
            "experts_per_chip": {"k": "lit", "v": 4},
            "num_experts_per_tok": {"k": "lit", "v": 4},
            "seq_len_per_chip": {"k": "lit", "v": 32},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "init_zeros": {"k": "lit", "v": True},
            "use_fp8_combine": {"k": "lit", "v": False},
        },
        "outs": [],
        "notes": (
            "hand-authored: dispatch buffer 640 rows x hidden 64 RM bf16 + metadata [.,3] INT"
            "32 (matches the 414 dispatch case), counts/region offsets [1,128] UINT32, seq_le"
            "n_per_chip 32, group 4, 4 experts/chip, top-4 || original: output shape assumed "
            "[1,1,S,K,H] | shrink: buffer 512 rows x 64, seq_len_per_chip=32, dispatch_group_"
            "size=3, experts_per_chip=4, top-k=4 kept; num_routed_experts=12 -> expert indice"
            "s < 12"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); fabric CCL (multi-device) -> no Quasar fabric"
        ),
        "id": "00_1x1x512x64_bf16_i-dram_mesh1x3_07b128",
        "kernel_key": [
            "CombineProgramFactory",
            "IS_TILE_LAYOUT=0",
            "fabric",
            "line3+",
            "AXIS",
            "fabric1d",
            "INIT_ZEROS=1",
            "bf16",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_combine.py:144"],
        },
    },
    {
        "op": "ttnn.experimental.deepseek_prefill.combine",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 1, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 512, 3],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dispatch_group_size": {"k": "lit", "v": 3},
            "experts_per_chip": {"k": "lit", "v": 4},
            "num_experts_per_tok": {"k": "lit", "v": 4},
            "seq_len_per_chip": {"k": "lit", "v": 32},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "init_zeros": {"k": "lit", "v": True},
            "use_fp8_combine": {"k": "lit", "v": False},
        },
        "outs": [],
        "notes": (
            "hand-authored: expert outputs = unified_routed_expert_moe's TILE buffer (bf8 on "
            "device -> BFLOAT16 here), 1152 rows x hidden 64 (matches the 541 dispatch case),"
            " metadata [.,3] INT32 RM, counts/offsets [1,128] UINT32, seq 32/chip, group 8, i"
            "nit_zeros = TtCombineModule default True || original: EP combine back to source "
            "chips along SP axis | shrink: buffer 512 rows x 64, seq_len_per_chip=32, dispatc"
            "h_group_size=3, experts_per_chip=4, top-k=4 kept; num_routed_experts=12 -> exper"
            "t indices < 12"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); fabric CCL (multi-device) -> no Quasar fabric"
        ),
        "id": "01_1x1x512x64_bf16_i-dram_mesh1x3_23ebec",
        "kernel_key": [
            "CombineProgramFactory",
            "IS_TILE_LAYOUT=1",
            "fabric",
            "line3+",
            "AXIS",
            "fabric1d",
            "INIT_ZEROS=1",
            "bf16",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_combine.py:144"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_combine(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
