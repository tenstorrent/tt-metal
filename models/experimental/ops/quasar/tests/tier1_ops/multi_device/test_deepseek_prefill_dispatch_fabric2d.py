# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.dispatch_fabric2d`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-26b-a4b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.dispatch_fabric2d"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.dispatch_fabric2d",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 2, "ring_size": 4, "wraps": True},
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
                "shape": [1, 32, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_offsets": {
                "k": "t",
                "shape": [4, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_dispatch_table": {
                "k": "t",
                "shape": [1, 129],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_token_counts": {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "expert_region_offsets": {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "padding_config": {"k": "lit", "v": None},
            "experts_per_chip": {"k": "lit", "v": 32},
            "num_routed_experts": {"k": "lit", "v": 128},
            "num_experts_per_tok": {"k": "lit", "v": 8},
            "metadata_len": {"k": "lit", "v": 3},
            "max_dispatch_buffer_token_size": {"k": "lit", "v": 2048},
            "seq_len_per_chip": {"k": "lit", "v": 32},
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 1},
            "fwd_vc_pages": {"k": "lit", "v": 64},
            "topology": {"k": "lit", "v": "Ring"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "hand-authored: gemma4 GEMMA4_MOE_DISPATCH_RING=1 path on the 4-chip ring: 32 tok"
            "ens/chip x hidden 64 RM bf16, top-8 of E=128 (32 experts/chip), all-rows offsets"
            " [4,128], dispatch table [1,129] (trailing -1 sentinel column), counts/region of"
            "fsets [1,128], buffer 2048 rows (= 32*4*8 + 32*32), fwd_vc_pages 64 (RING_DISPAT"
            "CH_FWD_VC_PAGES), no padding config (full chunk) || original: only when the cust"
            "om dispatch plan is not used; branch unresolved | shrink: mesh -> 4 devices on a"
            " wrap-wired ring (minimum: even, >= 4, Ring/Torus fabric)"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); needs a wrapped ring of >=4 devices"
        ),
        "id": "00_1x32x64_bf16_i-dram_mesh1x4_767cde",
        "kernel_key": ["DispatchFabric2dProgramFactory", "ring_even", "no_pad"],
        "covers": {
            "models": ["gemma-4-26b-a4b"],
            "merged_calls": 1,
            "sources": ["models/demos/gemma4/tt/experts/dispatch_prefill.py:768"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_dispatch_fabric2d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
