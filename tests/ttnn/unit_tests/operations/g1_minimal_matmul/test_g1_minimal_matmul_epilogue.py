# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1: the fused epilogue with every bias x activation (silu, exact gelu, swiglu; with and without bias)
on one shape per regime / epilogue realization (op_design.md, Block Operation Realization #3a / #3b / #3c):

  - R1a, raw K-walk, multi-K-block            -> #3a unary chain drain, #3b bias helper + packer Activation, #3c chain
  - R1a with operand residency (helper walk)  -> #3a folded into matmul_block's packer-thread Activation (no pass)
  - R1e (B + bias row multicast, resident)    -> the bias row riding B's tail, swiglu-permuted
  - R1b-bank                                  -> bank-run bias reads; swiglu + bias on the split partner exchange
  - R1b-bank, one tile row                    -> swiglu + bias on the one-sided partner exchange
  - deep K                                    -> swiglu + bias on the exchange with 5 K-blocks

The plans are pinned in test_g1_minimal_matmul_plan.py; here the numerics. Limits: the golden suite's own
(helpers.TOLERANCES), keyed by (output dtype, fp32_dest_acc_en)."""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_minimal_matmul.helpers import TOLERANCES
from eval.metrics import check_output
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

TILE = 32

SHAPES = [
    ((1, 512, 2048), (2048, 1024)),  # R1a, raw K-walk, 4 K-blocks
    ((1, 1024, 256), (256, 512)),  # R1a with B residency: the helper walk
    ((1, 4096, 128), (128, 128)),  # R1e (silu / gelu: R1a residency; swiglu: R1e)
    ((1, 128, 256), (256, 4096)),  # R1b-bank; swiglu: the split partner exchange
    ((1, 32, 1024), (1024, 2048)),  # one tile row; swiglu: the one-sided partner exchange
    ((1, 64, 8192), (8192, 256)),  # deep K; swiglu: the exchange over 5 K-blocks
    ((2, 100, 256), (256, 512)),  # folded leading dims, M non-aligned
]
SHAPE_IDS = [f"A{'x'.join(map(str, a))}_B{'x'.join(map(str, b))}" for a, b in SHAPES]

EPILOGUES = [
    ("none", "silu"),
    ("none", "gelu"),
    ("bias", "none"),
    ("bias", "silu"),
    ("bias", "gelu"),
    ("bias", "swiglu"),
    ("none", "swiglu"),
]


def _quantize_bf16(t):
    return t.to(torch.bfloat16).float()


def _swiglu_pairs(y):
    *lead, n = y.shape
    t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)


def _reference(a, b, bias, act):
    y = torch.matmul(a, b)
    if bias is not None:
        y = y + bias.reshape(-1)
    if act == "silu":
        return torch.nn.functional.silu(y)
    if act == "gelu":
        return torch.nn.functional.gelu(y)  # exact (erf)
    if act == "swiglu":
        return _swiglu_pairs(y)
    return y


def _kwargs(act):
    if act == "silu":
        return {"fused_activation": ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)}
    if act == "gelu":
        return {"fused_activation": (ttnn.UnaryOpType.GELU, 0.0)}
    if act == "swiglu":
        return {"fuse_swiglu": True}
    return {}


def _to_device(t, device):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


@pytest.mark.parametrize("bias_mode,act", EPILOGUES, ids=[f"{b}-{a}" for b, a in EPILOGUES])
@pytest.mark.parametrize("a_shape,b_shape", SHAPES, ids=SHAPE_IDS)
def test_epilogue(device, a_shape, b_shape, bias_mode, act):
    torch.manual_seed(7)
    n = b_shape[-1]
    A = _quantize_bf16(torch.randn(a_shape))
    B = _quantize_bf16(torch.randn(b_shape) / math.sqrt(b_shape[-2]))
    # distinct per column, so a bias added to the wrong column (or the gate / up halves swapped) cannot pass
    bias = _quantize_bf16(torch.randn(1, n)) if bias_mode == "bias" else None
    out = g1_minimal_matmul(
        _to_device(A, device),
        _to_device(B, device),
        _to_device(bias, device) if bias is not None else None,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        ),
        **_kwargs(act),
    )
    n_out = n // 2 if act == "swiglu" else n
    check_output(
        out,
        _reference(A, B.reshape(b_shape[-2], n), bias, act),
        shape=list(a_shape[:-1]) + [n_out],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[(ttnn.bfloat16, True)],
    )
