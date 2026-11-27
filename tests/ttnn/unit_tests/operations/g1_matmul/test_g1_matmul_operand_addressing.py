# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 pins: the K-tail mask's branches (kernels/g1_matmul_operand.hpp) and the operand page maps.

The acceptance test poisons K = 100 only (k_tail 4: the row mask's first-half branch, even lanes). These cover the
rest: an odd tail (bf16 half-word / bfp4 nibble lanes of the column mask under transpose_b), a tail >= 16 (the
second-half faces), every B format the mask knows (bf16, bfp8, bfp4), the transposed-A map with a folded single-B
batch, shared A with a ragged K, and the mask on a sharded regime's B landing (R2 height_sharded, R4w width_sharded).
Tile padding is poisoned with -42; it must never reach the output.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    TOLERANCES,
    activation_memory_config,
    check_output,
    create_ttnn_input_tensor,
    output_memory_config,
    stored_shape,
    weight_memory_config,
)
from ttnn.operations.g1_matmul import g1_matmul

BF16, BF8, BF4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b


def _run_poisoned(
    device, a_logical, b_logical, *, dtype, weight_dtype, transpose_a=False, transpose_b=False, placement="interleaved"
):
    torch.manual_seed(3)
    a_stored = stored_shape(list(a_logical), transpose_a)
    b_stored = stored_shape(list(b_logical), transpose_b)
    A = torch.randn(a_stored)
    B = torch.randn(b_stored) / math.sqrt(a_logical[-1])
    act_mc = activation_memory_config(placement, a_stored, dtype, device, {})
    w_mc = weight_memory_config(placement, b_stored, device, {})
    ttnn_A = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    ttnn_B = create_ttnn_input_tensor(B, device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    ttnn_A = ttnn.fill_implicit_tile_padding(ttnn_A, -42.0)
    ttnn_B = ttnn.fill_implicit_tile_padding(ttnn_B, -42.0)
    if act_mc is not None and act_mc != ttnn.DRAM_MEMORY_CONFIG:
        ttnn_A = ttnn.to_memory_config(ttnn_A, act_mc)
    if w_mc is not None and w_mc != ttnn.DRAM_MEMORY_CONFIG:
        ttnn_B = ttnn.to_memory_config(ttnn_B, w_mc)
    a_dev, b_dev = ttnn.to_torch(ttnn_A).float(), ttnn.to_torch(ttnn_B).float()
    a = a_dev.transpose(-1, -2) if transpose_a else a_dev
    b = b_dev.transpose(-1, -2) if transpose_b else b_dev
    expected = torch.matmul(a, b)
    out_mc, _ = output_memory_config(placement, act_mc, list(expected.shape), dtype, device, {})
    out = g1_matmul(ttnn_A, ttnn_B, transpose_a=transpose_a, transpose_b=transpose_b, memory_config=out_mc)
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[(dtype, True)],
    )


MASK_CASES = [
    # (A logical, B logical, transpose_a, transpose_b): k_tail = K % 32
    (((1, 64, 77), (77, 96)), False, False),  # k_tail 13: row mask, odd tail
    (((1, 64, 113), (113, 64)), False, False),  # k_tail 17: row mask, second-half faces only
    (((1, 64, 77), (77, 96)), False, True),  # column mask, odd lanes (half-word / nibble)
    (((1, 64, 113), (113, 64)), False, True),  # column mask, faces 1 / 3 partial only
    (((2, 3, 64, 77), (77, 64)), True, False),  # transposed A of a folded single-B batch, ragged K
    (((2, 64, 77), (2, 77, 96)), True, True),  # batched, both transposed
]


@pytest.mark.parametrize("weight_dtype", [BF16, BF8, BF4], ids=["b_bf16", "b_bf8b", "b_bf4b"])
@pytest.mark.parametrize(
    "shapes,ta,tb", MASK_CASES, ids=[f"K{s[0][-1]}-ta{int(a)}-tb{int(b)}-{len(s[0])}d" for s, a, b in MASK_CASES]
)
def test_k_tail_mask_formats(device, shapes, ta, tb, weight_dtype):
    _run_poisoned(device, *shapes, dtype=BF16, weight_dtype=weight_dtype, transpose_a=ta, transpose_b=tb)


@pytest.mark.parametrize("shapes", [((1, 1, 64, 77), (1, 3, 77, 96)), ((1, 96, 50), (4, 50, 64))], ids=["4d", "3d"])
def test_shared_a_ragged_k(device, shapes):
    """batched_shared_a with K padding: one A for every batch of B, the mask on every batch's B."""
    _run_poisoned(device, *shapes, dtype=BF8, weight_dtype=BF8)


@pytest.mark.parametrize("placement", ["height_sharded", "width_sharded"])
def test_k_tail_mask_sharded(device, placement):
    """The mask on a sharded regime's B landing (R2 / R4w): poisoned B padding, sharded A."""
    _run_poisoned(device, (1, 64, 100), (100, 128), dtype=BF16, weight_dtype=BF16, placement=placement)
