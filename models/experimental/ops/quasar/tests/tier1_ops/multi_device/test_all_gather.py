# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.all_gather`` (multi-device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 61 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.1-8b-dp-galaxy,
qwen3.6-27b, tt-transformers-common, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.all_gather"

CASES = [
    {
        "op": "ttnn.all_gather",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "num_links": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "sampling top-k values/indices gather | shrink: mesh kept (axis)",
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "00_1x1x32x32_bf16_i-dram_mesh1x2_ac79ec",
        "kernel_key": ["AllGatherMulticastFactory", "line2", "Linear", "fabric1d", "axis_none_1d"],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/common/sampling/tt_sampling.py:835",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:877",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1035",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1184",
            ],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 3], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 1, "ring_size": 3, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "LogProbsCalculator._perform_all_gather (tt_ccl=None -> ttnn.all_gather) of local"
            " max / sum(exp) | shrink: mesh [1, 8]->[1, 3] ring 8->3"
        ),
        "id": "01_1x1x32x1_bf16_i-dram_mesh1x3_57b156",
        "kernel_key": ["AllGatherMulticastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "tt-transformers-common"],
            "merged_calls": 12,
            "sources": [
                "model.py:1650)",
                "models/common/sampling/tt_log_probs.py:298",
                "models/demos/gemma4/tt/ccl.py:967",
                "models/demos/gemma4/tt/ccl.py:967 (ccl_allgather dim=2 via layer.py:405,478,493",
                "models/demos/gemma4/tt/ccl.py:967 (ccl_allgather via model.py:1836 embed_tokens)",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 3], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "num_links": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "cluster_axis": {"k": "lit", "v": None},
            "topology": {"k": "lit", "v": "Linear"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | tt_cc"
            "l has no line_all_gather -> ttnn.all_gather fallback | test always calls k=1,p=0"
            ",temp=1 (top-k path); vocab sharded on last dim; 151936/8 not tile-aligned (per-"
            "device 18992 logical) | tt_ccl has no line_all_gather -> ttnn.all_gather fallbac"
            "k | vocab 1024; k/p/temp sweep values only change runtime tensors | tt_ccl has n"
            "o line_all_gather -> ttnn.all_gather fallback | padded vocab 152064, valid 15193"
            "6 | tt_ccl has no line_all_gather -> ttnn.all_gather fallback | same as padded-t"
            "ail test but with sub_core_grids=_sub_core_grids_for_32_users() on all ops (not "
            "encoded) | tt_ccl has no line_all_gather -> ttnn.all_gather fallback | test-side"
            " direct op | shrink: mesh [1, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": None, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "02_1x1x32x32_bf16_i-dram_mesh1x3_589049",
        "kernel_key": ["AllGatherMulticastFactory", "line3+", "Linear", "fabric1d", "axis_none_1d"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": [
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:877",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1035",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1184",
            ],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf", "bh_galaxy", "wh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | LogProbsCalculator (old single-token path), tp_axis=1, D=8; onl"
            "y on 8/32-device meshes | LogProbsCalculator (top-K path, use_topk_logprobs), tp"
            "_axis=1, D=8; only on 8/32-device meshes | shrink: mesh [4, 8]->[1, 4] ring 8->4"
        ),
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": None, "dim": 1, "ring_size": 4, "wraps": True},
        "id": "03_1x1x32x1_bf16_i-dram_mesh1x4_b0272f",
        "kernel_key": ["AllGatherMulticastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        "covers": {
            "models": ["deepseek-v3-tg", "glm53-flash", "gpt-oss-120b", "qwen3.6-27b"],
            "merged_calls": 16,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.gather",
                "models/common/sampling/tt_log_probs.py:298",
                "models/common/sampling/tt_sampling.py:835",
                "models/common/sampling/tt_sampling.py:835 (via :1371)",
                "models/common/sampling/tt_sampling.py:835 (via :1397)",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("log-prob global max/sum gather across devices | shrink: mesh [1, 8]->[1, 4] ring" " 8->4"),
        "ccl": {"cluster_axis": None, "topology": "Ring", "num_links": 2, "dim": 1, "ring_size": 4, "wraps": True},
        "id": "04_1x1x32x1_bf16_i-dram_mesh1x4_c5dd21",
        "kernel_key": ["AllGatherMulticastFactory", "ring_even", "Ring", "fabric1d", "axis_none_1d"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 5,
            "sources": ["models/common/sampling/tt_log_probs.py:298", "models/common/sampling/tt_sampling.py:835"],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["gemma-4-31b", "gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32768],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 98304],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefill logits gathered (host argmax of the first token); decode with on-device "
            "sampling keeps them sharded | shrink: mesh [1, 4]->[1, 3] ring 4->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "05_1x1x32x32768_bf16_i-dram_mesh1x3_808139",
        "kernel_key": ["AllGatherUnicastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 1,
            "sources": ["models/demos/gemma4/tt/ccl.py:967 (ccl_allgather via model.py:1815)"],
        },
    },
    {
        "op": "ttnn.all_gather",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 1, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [128, 640],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dim": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "subdevice_id": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "num_links": {"k": "lit", "v": None},
            "topology": {"k": "lit", "v": "Ring"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [128, 2560],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh kept (axis)",
        "id": "06_128x640_bf16_i-dram_mesh1x4_1175ff",
        "kernel_key": ["AllGatherUnicastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b", "z-image-turbo"],
            "merged_calls": 21,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.gather",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:gather",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:latents (_gather_local)",
                "models/demos/gpt_oss/tt/batched_prefill.py:153",
                "models/demos/gpt_oss/tt/experts/operations.py:106",
                "... +1 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_gather(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
