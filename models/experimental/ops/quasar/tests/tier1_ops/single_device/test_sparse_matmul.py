# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.sparse_matmul`` (single device).

6 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/matmul.md``),
merged from 47 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-26b-a4b, gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.sparse_matmul"

CASES = [
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": [32, 32]},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                },
            },
        },
        "outs": [],
        "notes": ("experts.decode_forward (seq_len==1, unfused) | shrink: shrunk by kernel_keys/mat" "mul.py"),
        "id": "00_1x1x1x64_bf16_i-dram_a64679",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", False],
            ["b_sparse", True],
            ["nnz_given", False],
            ["batch_valid_dfb", True],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", True],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b"],
            "merged_calls": 8,
            "sources": [
                "models/demos/gemma4/tt/experts/decode.py:203",
                "models/demos/gpt_oss/tt/experts/decode.py:73",
                "models/demos/gpt_oss/tt/experts/decode.py:99",
            ],
        },
    },
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": [32, 32]},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_subblock_h": 1,
                    "note": (
                        "_build_sparse_matmul_config with _prefill_sparse_matmul_knobs (grid=device 11x10" " assumed)"
                    ),
                    "out_block_w": 1,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [],
        "notes": (
            "GEMMA4_SPARSE_MM_PREFILL_DENSE_GATE_UP default 1: whole chunk vs every local exp"
            "ert with the all-ones prefill_sparsity; output reshaped to [1,32,S,1408] | shrin"
            "k: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if"
            " block-float, -> BFLOAT16)"
        ),
        "id": "01_1x1x32x32_bf16_i-dram_8d6624",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", False],
            ["b_sparse", True],
            ["nnz_given", True],
            ["batch_valid_dfb", False],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", False],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b"],
            "merged_calls": 3,
            "sources": ["models/demos/gemma4/tt/experts/prefill.py:191"],
        },
    },
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": "ttnn.Tile([32, 32])"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": False,
                    "fused_activation": None,
                    "mcast_in0": True,
                },
            },
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
        },
        "outs": [None],
        "notes": (
            " | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 ("
            "bias, if block-float, -> BFLOAT16)"
        ),
        "id": "02_1x1x32x64_bf16_i-dram_c44f64",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", False],
            ["b_sparse", True],
            ["nnz_given", True],
            ["batch_valid_dfb", False],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", True],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 19,
            "sources": [
                "models/demos/gpt_oss/tt/experts/prefill.py:120",
                "models/demos/gpt_oss/tt/experts/prefill.py:91",
            ],
        },
    },
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": [32, 32]},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "out_subblock_h": 1,
                },
            },
            "is_input_a_sparse": {"k": "lit", "v": True},
        },
        "outs": [],
        "notes": ("experts.decode_forward (seq_len==1, unfused) | shrink: shrunk by kernel_keys/mat" "mul.py"),
        "id": "03_1x2x1x32_bf16_i-dram_0302ef",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", True],
            ["b_sparse", True],
            ["nnz_given", False],
            ["batch_valid_dfb", True],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", False],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b"],
            "merged_calls": 6,
            "sources": [
                "models/demos/gemma4/tt/experts/decode.py:219",
                "models/demos/gpt_oss/tt/experts/decode.py:131",
            ],
        },
    },
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": [32, 32]},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_subblock_h": 1,
                    "note": "as above",
                    "out_block_w": 1,
                },
            },
            "is_input_a_sparse": {"k": "lit", "v": True},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [],
        "notes": (
            " | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 ("
            "bias, if block-float, -> BFLOAT16)"
        ),
        "id": "04_1x2x32x32_bf16_i-dram_e2a199",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", True],
            ["b_sparse", True],
            ["nnz_given", True],
            ["batch_valid_dfb", False],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", False],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b"],
            "merged_calls": 10,
            "sources": [
                "models/demos/gemma4/tt/experts/prefill.py:234",
                "models/demos/gpt_oss/tt/experts/prefill.py:183",
            ],
        },
    },
    {
        "op": "ttnn.sparse_matmul",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "sparsity": {
                "k": "t",
                "shape": [1, 1, 1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "nnz": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_tile": {"k": "lit", "v": "ttnn.Tile([32, 32])"},
            "is_input_a_sparse": {"k": "lit", "v": True},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "out_block_h": 1,
                    "out_block_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": False,
                    "fused_activation": None,
                    "mcast_in0": True,
                },
            },
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
        },
        "outs": [None],
        "notes": (
            " | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 ("
            "bias, if block-float, -> BFLOAT16)"
        ),
        "id": "05_1x2x32x64_mxfp8_i-dram_c1e77b",
        "kernel_key": [
            "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["a_sparse", True],
            ["b_sparse", True],
            ["nnz_given", True],
            ["batch_valid_dfb", False],
            ["indices", False],
            ["bias", False],
            ["multi_core", True],
            ["fp32_acc", False],
            ["l1acc", True],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts/prefill.py:183"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sparse_matmul(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
