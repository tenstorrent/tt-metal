# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.dispatch`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 5 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.dispatch"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.dispatch",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": None, "ring_size": 3, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "indices_tensor": {
                "k": "t",
                "shape": [1, 32, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_offsets_tensor": {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_dispatch_table_tensor": {
                "k": "t",
                "shape": [1, 12],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "padding_config": {"k": "lit", "v": None},
            "scales_tensor": {"k": "lit", "v": None},
            "fp8_scaled_input": {"k": "lit", "v": False},
            "dispatch_group_size": {"k": "lit", "v": 3},
            "experts_per_chip": {"k": "lit", "v": 4},
            "num_routed_experts": {"k": "lit", "v": 12},
            "num_experts_per_tok": {"k": "lit", "v": 4},
            "metadata_len": {"k": "lit", "v": 3},
            "max_dispatch_buffer_token_size": {"k": "lit", "v": 512},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "fp8_output": {"k": "lit", "v": False},
            "subdevice_id": {"k": "lit", "v": None},
            "num_workers_per_sender": {"k": "lit", "v": 1},
        },
        "outs": [],
        "notes": (
            "hand-authored: 32 tokens/chip x hidden 64 RM bf16, top-4 of E=128 (4 experts/chi"
            "p, dispatch group 4 along axis 1), offsets [1,128] UINT32 + dispatch table [1,12"
            "8] INT32 RM DRAM, buffer 640 rows (= 32*4*4 + 32*4) | shrink: 32 tokens/chip, hi"
            "dden 64, dispatch_group_size=3 (= axis extent), num_routed_experts=12 (experts_p"
            "er_chip=4 x group; one dispatch group), top-k=4 kept, buffer 512 rows. Tests mus"
            "t draw expert indices < 12; offsets/dispatch table from offset_cumsum / setup fo"
            "r this E"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); fabric CCL (multi-device) -> no Quasar fabric"
        ),
        "id": "00_1x32x64_bf16_i-dram_mesh1x3_a13923",
        "kernel_key": [
            "DispatchProgramFactory",
            "row_major",
            "fabric",
            "line3+",
            "AXIS",
            "fabric1d",
            "SPARSE_MCAST",
            "no_pad",
            "no_fp8_scaled",
            "bf16_out",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_dispatch.py:281"],
        },
    },
    {
        "op": "ttnn.experimental.deepseek_prefill.dispatch",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 1, "ring_size": 3, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "indices_tensor": {
                "k": "t",
                "shape": [1, 32, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_offsets_tensor": {
                "k": "t",
                "shape": [1, 12],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_dispatch_table_tensor": {
                "k": "t",
                "shape": [1, 12],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "padding_config": {"k": "lit", "v": None},
            "scales_tensor": {"k": "lit", "v": None},
            "fp8_scaled_input": {"k": "lit", "v": False},
            "dispatch_group_size": {"k": "lit", "v": 3},
            "experts_per_chip": {"k": "lit", "v": 4},
            "num_routed_experts": {"k": "lit", "v": 12},
            "num_experts_per_tok": {"k": "lit", "v": 4},
            "metadata_len": {"k": "lit", "v": 3},
            "max_dispatch_buffer_token_size": {"k": "lit", "v": 512},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "fp8_output": {"k": "lit", "v": False},
            "subdevice_id": {"k": "lit", "v": None},
            "num_workers_per_sender": {"k": "lit", "v": 2},
        },
        "outs": [],
        "notes": (
            "hand-authored: 32 tokens/chip x hidden 64 TILE bf16, top-4 of E=128 (4 experts/c"
            "hip, dispatch group 8 along axis 1), offsets/table [1,128], buffer 1152 rows (= "
            "32*8*4 + 32*4); subdevice_id dropped (perf only), num_workers_per_sender = TtDis"
            "patchModule default 2 || original: EP=32 dispatch over the SP axis; constants fr"
            "om deepseek init_helpers.compute_constants (seq 128/chip): max_tok 1024/expert, "
            "buffer 4192 rows | shrink: 32 tokens/chip, hidden 64, dispatch_group_size=3 (= a"
            "xis extent), num_routed_experts=12 (experts_per_chip=4 x group; one dispatch gro"
            "up), top-k=4 kept, buffer 512 rows. Tests must draw expert indices < 12; offsets"
            "/dispatch table from offset_cumsum / setup for this E"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); fabric CCL (multi-device) -> no Quasar fabric"
        ),
        "id": "01_1x32x64_bf16_i-dram_mesh1x3_e393e3",
        "kernel_key": [
            "DispatchProgramFactory",
            "tile",
            "fabric",
            "line3+",
            "AXIS",
            "fabric1d",
            "SPARSE_MCAST",
            "no_pad",
            "no_fp8_scaled",
            "bf16_out",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3_d_p/tt/moe/tt_dispatch.py:281"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_dispatch(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
