# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 bench: the M = 128 Qwen3.8 prefill family (PERF FOCUS 1 = gate_up, A in L1) at its golden config
(bf16 x bfp4 -> bf16, LoFi, fp32 DEST), one dispatch per case, for
`scripts/run_safe_pytest.sh --profile --no-py-zones` (DEVICE KERNEL DURATION of the GenericOpDeviceOperation rows).

Knob overrides for tuning without editing the descriptor: G1_KNOBS="NAME=value,NAME=value" sets module globals of
g1_linear_program_descriptor for the test's duration (python literals; e.g. G1_KNOBS="ACT_STREAM_DEPTH=3"). The
plan is printed per case. Correctness is checked against the golden soft gate (LOW_FIDELITY_TOLERANCES[(bf16, True)]:
PCC >= 0.9995, relative RMS <= 0.02)."""

from __future__ import annotations

import ast
import math
import os

import pytest
import ttnn

import importlib

# perf_experiments/bank_k_tail_split: G1_VARIANT=base (fork of the op as-is) | cand (K tail split on the bank walk)
_V = os.environ.get("G1_VARIANT", "base")
_pkg = importlib.import_module(f"ttnn.operations.g1_linear.perf_experiments.bank_k_tail_split.{_V}")
g1_linear = _pkg.g1_linear
pd = importlib.import_module(
    f"ttnn.operations.g1_linear.perf_experiments.bank_k_tail_split.{_V}.g1_linear_program_descriptor"
)

BF16, BFP4 = ttnn.bfloat16, ttnn.bfloat4_b


def _knobs():
    out = {}
    for item in filter(None, os.environ.get("G1_KNOBS", "").split(",")):
        name, val = item.split("=", 1)
        try:
            out[name.strip()] = ast.literal_eval(val.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = val.strip()
    return out


@pytest.fixture
def knobs(monkeypatch):
    for name, val in _knobs().items():
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, val)


def _check(got, ref):
    import torch  # local: no global torch import under ttnn/

    got, ref = got.flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    return pcc, rms


@pytest.mark.parametrize(
    "m,k,n,a_l1",
    [
        pytest.param(128, 5120, 8704, True, id="gate_up_l1"),  # PERF FOCUS 1
        pytest.param(128, 5120, 4160, True, id="in_proj_l1"),
        pytest.param(128, 1536, 5120, True, id="out_proj_l1"),
        pytest.param(128, 4352, 5120, True, id="down_l1"),
        pytest.param(128, 5120, 3584, False, id="qkvg_dram"),
        pytest.param(128, 5120, 8704, False, id="gate_up_dram"),
        pytest.param(128, 1536, 5120, False, id="o_proj_dram"),
        pytest.param(128, 4352, 5120, False, id="down_dram"),
    ],
)
def test_prefill128(device, knobs, m, k, n, a_l1):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(
        A,
        dtype=BF16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if a_l1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    b = ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out_probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), BF16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, _ = pd.plan(a, b, out_probe, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
    ttnn.deallocate(out_probe)
    print(f"\nPLAN[{_V}] {m}x{k}x{n} a_l1={a_l1}: {grid}\n  {blk}")
    if grid.placement == "bank" and os.environ.get("G1_LAYOUT"):
        gx, gy = device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y
        lay = pd.bank_layout(geom, gx, gy, fill=pd.bank_fill(geom, grid))
        for y in range(gy):
            print(f"LAYOUT y {y} " + " ".join(f"{lay[(x, y)][0]}:{lay[(x, y)][2]}" for x in range(gx)))
    out = g1_linear(a, b, dtype=BF16, compute_kernel_config=cfg)
    ref = A.float() @ ttnn.to_torch(b).float()
    pcc, rms = _check(ttnn.to_torch(out).float(), ref)
    print(f"ACC {m}x{k}x{n}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    if not pd.ABLATE_DEFINES:  # payload stubs (perf ablations) produce garbage by design
        assert pcc >= 0.9995 and rms <= 0.02


@pytest.mark.parametrize("dtype", [ttnn.float32, BF16], ids=["fp32", "bf16"])
def test_flux_linear_2(device, knobs, dtype):
    """FLUX.2 timestep / guidance linear_2: (1, 6144) x (6144, 6144) bf16, HiFi2, output in A's dtype (an R1b K-walk)."""
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    A = torch.randn(1, 6144)
    B = torch.randn(6144, 6144) / math.sqrt(6144)
    a = ttnn.from_torch(A, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out_probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 6144]), dtype, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, _ = pd.plan(a, b, out_probe, True, device, math_fidelity=ttnn.MathFidelity.HiFi2)
    ttnn.deallocate(out_probe)
    print(f"\nPLAN flux {dtype}: {grid}\n  {blk}")
    out = g1_linear(a, b, compute_kernel_config=cfg)
    ref = ttnn.to_torch(a).float() @ ttnn.to_torch(b).float()
    pcc, rms = _check(ttnn.to_torch(out).float(), ref)
    print(f"ACC flux 1x6144x6144 {dtype}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    if not pd.ABLATE_DEFINES:
        assert pcc >= 0.9995 and rms <= 0.02


@pytest.mark.parametrize(
    "m,k,n,wdt",
    [
        pytest.param(32, 15360, 3072, ttnn.bfloat4_b, id="m32_15360x3072"),
        pytest.param(64, 5120, 8704, ttnn.bfloat4_b, id="m64_gate_up"),
        pytest.param(256, 5120, 8704, ttnn.bfloat4_b, id="m256_gate_up"),
        pytest.param(256, 6144, 9216, ttnn.bfloat8_b, id="m256_6144x9216_bf8"),
        pytest.param(512, 5120, 8704, ttnn.bfloat4_b, id="m512_gate_up"),
    ],
)
def test_bank_family(device, knobs, m, k, n, wdt):
    """Other R1b bank-split walks whose K-walk ACT_STREAM_HEAVY_A_DEPTH re-solves (A in DRAM, LoFi)."""
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out_probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), BF16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, _ = pd.plan(a, b, out_probe, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
    ttnn.deallocate(out_probe)
    print(f"\nPLAN {m}x{k}x{n}: {grid}\n  {blk}")
    out = g1_linear(a, b, dtype=BF16, compute_kernel_config=cfg)
    ref = A.float() @ ttnn.to_torch(b).float()
    pcc, rms = _check(ttnn.to_torch(out).float(), ref)
    print(f"ACC {m}x{k}x{n}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    if not pd.ABLATE_DEFINES:  # LOW_FIDELITY_TOLERANCES: bf16 out (0.9995, 0.02); a bf8b weight at LoFi (0.999, 0.06)
        assert pcc >= (0.9995 if wdt == BF16 or wdt == ttnn.bfloat4_b else 0.999) and rms <= (
            0.02 if wdt == ttnn.bfloat4_b else 0.06
        )


@pytest.mark.parametrize(
    "m,k,n,a_l1,depth",
    [
        pytest.param(128, 5120, 8704, True, 3, id="gate_up_bound_by_B"),  # B = 2.1 x A at the injector price
        pytest.param(128, 5120, 4160, True, 4, id="in_proj_bound_by_A"),  # B = 1.0 x A: keeps ACT_STREAM_DEPTH
    ],
)
def test_heavy_a_ring_plan(device, m, k, n, a_l1, depth):
    """Refinement 3 pin: ACT_STREAM_HEAVY_A_DEPTH shallows the rings of an A-heavy, B-bound bank walk only, and keeps
    its blocking (the same K-walk as at ACT_STREAM_DEPTH)."""
    a = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, m, k]), BF16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG if a_l1 else None
    )
    b = ttnn.allocate_tensor_on_device(ttnn.Shape([k, n]), BFP4, ttnn.TILE_LAYOUT, device)
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), BF16, ttnn.TILE_LAYOUT, device)
    lofi = ttnn.MathFidelity.LoFi
    geom, grid, blk, _ = pd.plan(a, b, o, True, device, math_fidelity=lofi)
    assert grid.placement == "bank" and pd.operand_mode(geom, grid, blk) == 2
    assert (blk.depth_act, blk.depth_weight) == (depth, depth)
    old = pd.ACT_STREAM_HEAVY_A_DEPTH
    try:
        pd.ACT_STREAM_HEAVY_A_DEPTH = 0
        _, grid0, blk0, _ = pd.plan(a, b, o, True, device, math_fidelity=lofi)
    finally:
        pd.ACT_STREAM_HEAVY_A_DEPTH = old
    assert grid0 == grid and (blk0.depth_act, blk0.depth_weight) == (pd.ACT_STREAM_DEPTH, pd.ACT_STREAM_DEPTH)
    assert blk0.block_k_tiles == blk.block_k_tiles and blk0.num_k_blocks == blk.num_k_blocks
    assert (blk0.block_m_tiles, blk0.block_n_tiles) == (blk.block_m_tiles, blk.block_n_tiles)


@pytest.mark.parametrize(
    "m,k,n,wdt",
    [
        pytest.param(1024, 5120, 8704, ttnn.bfloat4_b, id="m1024"),
        pytest.param(2048, 5120, 8704, ttnn.bfloat4_b, id="m2048"),
        pytest.param(1024, 4352, 5120, ttnn.bfloat8_b, id="m1024_bf8"),
    ],
)
def test_multiblock(device, knobs, m, k, n, wdt):
    """bank_k_tail_split correctness probe: bank walks with more than one block per core (phantom A slots across
    blocks), if the planner picks them."""
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out_probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), BF16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, _ = pd.plan(a, b, out_probe, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
    ttnn.deallocate(out_probe)
    print(f"\nPLAN[{_V}] {m}x{k}x{n}: {grid}\n  {blk}")
    out = g1_linear(a, b, dtype=BF16, compute_kernel_config=cfg)
    ref = A.float() @ ttnn.to_torch(b).float()
    pcc, rms = _check(ttnn.to_torch(out).float(), ref)
    print(f"ACC {m}x{k}x{n}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    assert pcc >= (0.9995 if wdt == ttnn.bfloat4_b else 0.999) and rms <= (0.02 if wdt == ttnn.bfloat4_b else 0.06)
