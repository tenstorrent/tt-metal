# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf 1 guard set: one representative (> 32 tiles) per interleaved kernel path outside the R1b bank family, for
`scripts/run_safe_pytest.sh --profile --no-py-zones` (DEVICE KERNEL DURATION per case). Each case prints its plan
(regime, blocking) and checks correctness against torch (PCC / relative RMS)."""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear import g1_linear

BF16, BFP8, BFP4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b


@pytest.mark.parametrize(
    "a_shape,b_shape,transpose,wdt,fidelity",
    [
        pytest.param((1, 1024, 1024), (1024, 1024), None, BFP8, "HiFi2", id="r1a_1024sq"),
        pytest.param((1, 384, 1024), (1024, 1024), None, BFP8, "HiFi2", id="stock_384x1024"),
        pytest.param((1, 4096, 256), (256, 128), None, BFP8, "HiFi2", id="r1e_tall"),
        pytest.param((1, 4, 256, 512), (1, 4, 512, 1024), None, BFP8, "HiFi2", id="r1d_batched"),
        pytest.param((2, 256, 384), (1152, 384), "b", BFP8, "HiFi2", id="r1b_flat_transpose_b"),
        pytest.param((1, 1024, 2048), (2048, 4096), None, BFP8, "HiFi2", id="mid_m_1024"),
        pytest.param((1, 256), (256, 6144), None, BF16, "HiFi2", id="flux_linear_1_bf16"),
        # Perf 2: flat (not bank-local) R1b B streams at the focus's scale -- the capped continuous B stream's flat walk.
        pytest.param((1, 128, 5120), (8704, 5120), "b", BFP4, "LoFi", id="r1b_flat_tb_gate_up"),
        pytest.param((1, 128, 5120), (5120, 4128), None, BFP4, "LoFi", id="r1b_flat_n129"),
    ],
)
def test_guard(device, a_shape, b_shape, transpose, wdt, fidelity):
    torch.manual_seed(0)
    A = torch.randn(*a_shape)
    B = torch.randn(*b_shape) / math.sqrt(b_shape[-1] if transpose == "b" else b_shape[-2])
    a = ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity), fp32_dest_acc_en=True, math_approx_mode=False
    )
    from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

    n = b_shape[-2] if transpose == "b" else b_shape[-1]
    out_probe = ttnn.allocate_tensor_on_device(ttnn.Shape([*a_shape[:-1], n]), BF16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, _ = pd.plan(
        a, b, out_probe, True, device, math_fidelity=getattr(ttnn.MathFidelity, fidelity), transpose_b=transpose == "b"
    )
    print(f"\nPLAN guard {a_shape}x{b_shape}: {grid} mode={pd.operand_mode(geom, grid, blk)}")
    ttnn.deallocate(out_probe)
    out = g1_linear(a, b, transpose_b=transpose == "b", compute_kernel_config=cfg)
    got = ttnn.to_torch(out).float()
    Bq = ttnn.to_torch(b).float().reshape(B.shape)  # the device's (quantized) weight: bfp4 alone is ~0.11 rel RMS
    ref = A @ (Bq.transpose(-1, -2) if transpose == "b" else Bq)
    got, ref = got.reshape(ref.shape).flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(f"ACC guard {a_shape}x{b_shape}{' T' + transpose if transpose else ''}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    assert pcc >= 0.999 and rms <= 0.03
