# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: R1g (`interleaved_b_resident_stream_out`, op_design.md) -- the R1a walk with the B slab resident and
one-row M-blocks of all of K, whose output streams across the walk on both NoCs (TAIL_SPLIT_BLOCKS = 0).

Pins the plan (the PERF FOCUS 2 shape lands in R1g) and checks numerics on the paths R1g adds: every block's output
split between the writer (NoC1) and the reader (NoC0), a ragged M whose padded trailing M-blocks carry 0 valid rows,
an epilogue pass (bias + silu) on the resident walk, the write-order stagger, and the parked levers (read stagger,
stateful slab stripe read)."""

from __future__ import annotations

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd


def _tensors(device, m, k, n, wdt, bias):
    torch.manual_seed(0)
    a = ttnn.from_torch(torch.randn(1, m, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.randn(k, n) / k**0.5, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    row = ttnn.from_torch(torch.randn(1, n), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device) if bias else None
    return a, b, row


def _plan(device, a, b, row, n, epilogue, fidelity):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a.shape)[:-1] + [n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, _ = pd.plan(a, b, out, True, device, epilogue=epilogue, row=row, math_fidelity=fidelity)
    out.deallocate()
    return geom, grid, blk


def _check(a, b, row, out, act):
    ref = ttnn.to_torch(a).float() @ ttnn.to_torch(b).float()
    if row is not None:
        ref = ref + ttnn.to_torch(row).float().reshape(-1)
    if act == "silu":
        ref = torch.nn.functional.silu(ref)
    got = ttnn.to_torch(out).float()
    assert got.shape == ref.shape
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
    rel = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert pcc > 0.999 and rel < 0.02, f"pcc {pcc}, rel-RMS {rel}"


@pytest.fixture(autouse=True)
def _grid_at_least_8x8(device):
    g = device.compute_with_storage_grid_size()
    if g.x < 8 or g.y < 8:
        pytest.skip("the pinned plans assume a grid >= 8x8")


@pytest.mark.parametrize(
    "m, k, n, wdt, fidelity, bias, act",
    [
        (4096, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, False, None),  # PERF FOCUS 2
        (2048, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, False, None),
        (4000, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, False, None),  # ragged M: 0-row trailing blocks
        (4096, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, "silu"),  # epilogue pass on the walk
    ],
    ids=["focus2", "m2048", "ragged_m", "bias_silu"],
)
@pytest.mark.parametrize("variant", ["default", "read_stagger", "bank_order"])
def test_r1g_numerics(device, m, k, n, wdt, fidelity, bias, act, variant, monkeypatch):
    # The parked R1g levers (default False) stay correct: the operand read stagger and the stateful slab stripe read.
    monkeypatch.setattr(pd, "R1G_READ_STAGGER", variant == "read_stagger")
    monkeypatch.setattr(pd, "R1G_B_BANK_ORDER", variant == "bank_order")
    a, b, row = _tensors(device, m, k, n, wdt, bias)
    epilogue = pd.make_epilogue(bias, act or "none")
    geom, grid, blk = _plan(device, a, b, row, n, epilogue, fidelity)
    assert blk.r1g and blk.weight_resident and blk.num_k_blocks == 1
    assert pd.operand_mode(geom, grid, blk) == 1 and grid.placement in pd.R1G_PLACEMENTS
    fused = ttnn.UnaryOpType.SILU if act == "silu" else None
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    out = g1_minimal_matmul(a, b, row, fused_activation=fused, compute_kernel_config=cfg)
    _check(a, b, row, out, act)


def test_r1g_off_for_long_k_and_small_output(device):
    """The gates: a 16-bit DEST walk (no one-K-block chain) and a small-output shape keep their K-walks."""
    a, b, row = _tensors(device, 384, 4096, 1024, ttnn.bfloat16, False)
    _, _, blk = _plan(device, a, b, row, 1024, "none", ttnn.MathFidelity.HiFi4)
    assert not blk.r1g
