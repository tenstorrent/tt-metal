# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.untilize`` (single device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 45 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.1-8b,
llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, qwen3.6-27b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.untilize"

CASES = [
    {
        "op": "ttnn.untilize",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}},
        "outs": [],
        "notes": (
            "force-argmax; logits replicated (shard_vocab=False) so gather concatenates n cop"
            "ies | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x32x1056_bf16_i-dram_588a70",
        "kernel_key": ["ttnn.untilize", "UntilizeBlock", "I", "I", "bf16acc", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 19,
            "sources": [
                "models/common/sampling/tt_sampling.py:1083",
                "models/common/sampling/tt_sampling.py:1098",
                "models/common/sampling/tt_sampling.py:1214 (_untilize_for_argmax)",
                "models/demos/deepseek_v3/tests/unit/test_untilize.py:42",
                "models/demos/glm53_flash/tt/model_head.py:189",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}},
        "outs": [],
        "notes": (
            "force-argmax; logits replicated (shard_vocab=False) so gather concatenates n cop"
            "ies | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "01_1x1x64x32_bf16_i-dram_d7f598",
        "kernel_key": ["ttnn.untilize", "UntilizeMultiCore", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_untilize.py:42",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:510",
            ],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "02_1x1x64x32_u32_i-dram_90b15f",
        "kernel_key": ["ttnn.untilize", "UntilizeMultiCore", "I", "I", "fp32acc", ""],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 7,
            "sources": ["models/common/sampling/tt_sampling.py:1446"],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}, "sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | vocab"
            " 1024; k/p/temp sweep values only change runtime tensors | trace capture/replay "
            "(topk mode); trace ops not recorded | shrink: shapes reduced, key-preserving (ou"
            "ts dropped; recompute)"
        ),
        "id": "03_1x1x64x32_i32_i-dram_49ca06",
        "kernel_key": ["ttnn.untilize", "UntilizeMultiCore", "I", "I", "fp32acc", "int32"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:641",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1217",
            ],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_1x1x64x32_bf16_ws-l1_17c018",
        "kernel_key": ["ttnn.untilize", "UntilizeMultiCore", "WS-L1", "HS-L1", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2451"],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "05_1x1x64x32_bf16_hs-l1_77fba0",
        "kernel_key": ["ttnn.untilize", "UntilizeShardSpecIdentical", "HS-L1", "HS-L1", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2577"],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["llama3.1-8b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "use_multicore": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "sub_core_grids": {"k": "lit", "v": "prefetcher.all_worker_cores_range_set"},
        },
        "outs": [],
        "notes": (
            "prefetcher disables on-device sampling -> logits untilized for host sampling | s"
            "hrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-"
            "float -> MXFP8_E4M3"
        ),
        "id": "06_1x1x32x32_mxfp8_i-dram_a5699d",
        "kernel_key": ["ttnn.untilize", "UntilizeSubCoreGrids", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["llama3.1-8b", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_sampling.py:force_argmax", "models/ttt_compat/tt/model.py:1071"],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"use_multicore": {"k": "lit", "v": True}, "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x1x32x32_u32_i-dram_a39f4f",
        "kernel_key": ["ttnn.untilize", "UntilizeSubCoreGrids", "I", "I", "fp32acc", ""],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_sampling.py:1446", "models/common/sampling/tt_sampling.py:idx"],
        },
    },
    {
        "op": "ttnn.untilize",
        "models": ["qwen3.6-27b"],
        "phase": "spec_draft",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "argmax_last | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "08_1x1x1x1056_bf16_i-dram_9e4eec",
        "kernel_key": [
            "ttnn.untilize",
            "untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreBlockInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 2,
            "sources": ["models/demos/blackhole/qwen36/tt/mtp.py"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_untilize(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
