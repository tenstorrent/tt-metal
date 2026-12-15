# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry"

CASES = [
    {
        "op": "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 3, 96],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 32},
            {"k": "lit", "v": 32},
            {"k": "lit", "v": 32},
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "QkvCausalConv1dSiluProgramConfig",
                "fields": {"channel_chunk_size": 96},
            },
            "actual_start": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "actual_end": {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sequence_parallel_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); carry across"
            " the SP rows | full call per kda.py:537-552: SP over mesh axis 0 (sp_axis defaul"
            "t 0, sequence_parallel_size = mesh extent 8; the row-local wave mode also runs t"
            "he multi-rank exchange: kernels bind sp_size from the mesh) -> multi-device fabr"
            "ic history exchange; input = projected [1,32,8336] TILE DRAM (conv reads columns"
            " [0, 6144)); exchange_buffer [1,15,6144] RM DRAM zeros + 4 global semaphores on "
            "the exchange core (L1_SMALL) are created by the runtime (_HistoryExchange) | mes"
            "h normalized from [8, 4] (axis 0) | shrink: T 32->32; q=k=v=32, channel_chunk_si"
            "ze=96 (1 conv core + exchange core (7,0)); mesh -> [1, 2] (SP axis 1 keeps sp>1)"
            " | outs cleared (shapes changed)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": None, "ring_size": 2},
        "id": "00_1x32x96_bf16_i-dram_mesh1x2_e820a4",
        "kernel_key": [
            "QkvCausalConv1dSiluProgramFactory",
            ["exchange", True],
            ["token_paged", True],
            ["slab", False],
            ["actual_end", True],
            ["rm_input_tilize", False],
            ["sp>1", True],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/kda.py:537"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_qkv_causal_conv1d_silu_with_carry(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
