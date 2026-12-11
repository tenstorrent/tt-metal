# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The fused readout from the raw q rows (stage 4: `kernels.readout_fused`) vs float64, and its device time against
the path it replaces (q features kernel, state transpose + bf16 split, `kernels.readout`), both traced.
test_ops_openvdn.py imports the test, so the `ops` job step runs it (`PYTEST_K=readout_fused`).

Run (one chip): pytest models/tt_dit/tests/models/openvdn/test_kernels_readout_openvdn.py -s --tb=short
"""

from __future__ import annotations

import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.openvdn import linear_ops_openvdn as ops
from models.tt_dit.utils import tensor

FP32_PCC, FP32_RMSE = 0.99999, 0.005  # stages/README.md, as test_ops_openvdn.py
HEAD_DIM = 128


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a, b = expected.detach().flatten().double(), out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return pcc, (torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item()


def _check(name: str, out: torch.Tensor, expected: torch.Tensor, *, pcc: float, rmse: float) -> None:
    pcc_found, rmse_found = _metrics(out, expected)
    passed = not math.isnan(pcc_found) and pcc_found >= pcc and rmse_found <= rmse
    logger.info(f"{name}: PCC {pcc_found:.7f} (>= {pcc}), RMSE/std {rmse_found:.2e} (<= {rmse})")
    path = os.environ.get("OPENVDN_CHECKS")
    if path:
        with open(path, "a") as f:
            for metric, value, threshold in (("pcc", pcc_found, pcc), ("rel_rmse", rmse_found, rmse)):
                f.write(json.dumps(dict(name=name, metric=metric, value=value, threshold=threshold, passed=passed)) + "\n")
    assert passed, f"{name}: PCC {pcc_found:.7f} < {pcc} or RMSE/std {rmse_found:.2e} > {rmse}"


def _log_compare(name: str, out: torch.Tensor, other: torch.Tensor) -> None:
    pcc, rmse = _metrics(out, other)
    logger.info(f"{name}: PCC {pcc:.7f}, RMSE/std {rmse:.2e}")


def _to_device(x: torch.Tensor, device, dtype=ttnn.float32) -> ttnn.Tensor:
    return tensor.from_torch(x, device=device, dtype=dtype)
TRACED_ONE_CHIP = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [((1, 1), {"trace_region_size": 200_000_000})], indirect=True
)


def _traced_ms(device, fn, launches: int = 20, replays: int = 5) -> float:
    """Device time of one `fn` call: `launches` calls captured in one trace, replayed `replays` times (includes the
    op-to-op gaps of a traced block)."""
    fn()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    for _ in range(launches):
        fn()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    start = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ms = (time.perf_counter() - start) * 1e3 / (launches * replays)
    ttnn.release_trace(device, trace_id)
    return ms


@TRACED_ONE_CHIP
def test_readout_fused_kernel(mesh_device):
    """Production per-device shape on the frame-aligned layout: 35 frames of 1024-row slots from row 1536 of a
    38400-row buffer, 2 heads. q is the raw projection (bf16), the state fp32; the reference rounds the normalized
    q features to bf16 and reads out in float64. fp32 bars. Rows outside the frames must stay zero. Then the gated
    variants (gate tiles, the gate computed in the kernel), the state pre-split by state_gather, and a small shape."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    gen = torch.Generator().manual_seed(13)
    f, h, slot, row0, total = 35, 2, 1024, 1536, 38400
    q_rows = torch.randn(1, 1, total, h * HEAD_DIM, generator=gen).bfloat16()
    state = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5
    weight = 1.0 + 0.1 * torch.randn(HEAD_DIM, generator=gen)

    q = q_rows[0, 0, row0 : row0 + f * slot].double().reshape(f, slot, h, HEAD_DIM).permute(0, 2, 1, 3)
    s = torch.nn.functional.silu(q)
    query = torch.nn.functional.normalize(s, dim=-1, eps=1e-6).bfloat16().double()
    x = query @ state.double().transpose(-2, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.double()
    expected = torch.zeros(total, h * HEAD_DIM, dtype=torch.float64)
    expected[row0 : row0 + f * slot] = x.permute(0, 2, 1, 3).reshape(f * slot, h * HEAD_DIM)

    q_tt = _to_device(q_rows, mesh_device, ttnn.bfloat16)
    state_tt = _to_device(state, mesh_device)
    w_tt = _to_device(weight.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(), mesh_device)

    def rows_tt(dtype):
        return ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    out_tt, base_tt = rows_tt(ttnn.float32), rows_tt(ttnn.float32)
    down_t = (0.5 * torch.randn(1, 1, total, HEAD_DIM, generator=gen)).bfloat16()
    wg_t = (torch.randn(HEAD_DIM, h * HEAD_DIM, generator=gen) / HEAD_DIM**0.5).bfloat16()
    bg_t = (0.5 + 0.5 * torch.randn(1, h * HEAD_DIM, generator=gen)).bfloat16()
    gate_rows = tuple(_to_device(t, mesh_device, ttnn.bfloat16) for t in (down_t, wg_t, bg_t))

    def fused():
        return kernels.readout_fused(q_tt, state_tt, w_tt, out_tt, row0=row0, frame_stride=slot)

    if os.environ.get("OPENVDN_READOUT_PROFILE"):  # zones only (streaming profiler): a few plain launches
        out_p = rows_tt(ttnn.bfloat16)
        for _ in range(3):
            kernels.readout_fused(q_tt, state_tt, w_tt, out_p, row0=row0, frame_stride=slot, gate_rows=gate_rows)
        ttnn.synchronize_device(mesh_device)
        return

    def base():  # what forward_aligned ran before: three launches and the TTNN glue around the state
        query_tt = kernels.conv_temporal_features(q_tt, None, l2=True, rows=(f, slot, row0, slot))
        state_t = ops.split_bf16(ttnn.transpose(state_tt, -2, -1), 2)
        return kernels.readout(query_tt, state_t, w_tt, base_tt, row0=row0, frame_stride=slot)

    base()
    ttnn.synchronize_device(mesh_device)
    base_out = ttnn.to_torch(base_tt).double().reshape(total, -1)
    base_ms = _traced_ms(mesh_device, base)
    logger.info(f"readout base path (features + transpose/split + readout): {base_ms * 1e3:.1f} us traced per launch")
    _check("readout_base_path", base_out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)

    failures = []
    fused()
    ttnn.synchronize_device(mesh_device)
    out = ttnn.to_torch(out_tt).double().reshape(total, -1)
    fused_ms = _traced_ms(mesh_device, fused)
    logger.info(f"readout fused F{f} H{h} slot {slot}: {fused_ms * 1e3:.1f} us traced per launch")
    _log_compare("readout_fused vs base path", out, base_out)
    if not (bool((out[:row0] == 0).all()) and bool((out[row0 + f * slot :] == 0).all())):
        failures.append("rows outside the frames changed")
    try:
        _check("readout_fused_kernel", out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)
    except AssertionError as e:
        failures.append(str(e))

    # Gate tiles given: bf16(readout * gate) must be the fp32 readout times the bf16 gate, rounded once (to nearest;
    # ties away from zero, SFPSTOCHRND's rounding, or to even).
    gate_t = torch.sigmoid(torch.randn(1, 1, total, h * HEAD_DIM, generator=gen)).bfloat16()
    gate_tt = _to_device(gate_t, mesh_device, ttnn.bfloat16)
    product = out.float() * gate_t.float().reshape(total, -1)
    emulated, emulated_away = product.bfloat16(), _bf16_away(product)
    gated_tt = rows_tt(ttnn.bfloat16)

    def fused_gated():
        return kernels.readout_fused(q_tt, state_tt, w_tt, gated_tt, row0=row0, frame_stride=slot, gate=gate_tt)

    fused_gated()
    ttnn.synchronize_device(mesh_device)
    gated = ttnn.to_torch(gated_tt).reshape(total, -1)
    mismatches = min(int((gated != emulated).sum()), int((gated != emulated_away).sum()))
    gated_ms = _traced_ms(mesh_device, fused_gated)
    logger.info(
        f"readout fused gated: {gated_ms * 1e3:.1f} us traced per launch; {mismatches} of {gated.numel()} differ "
        f"from bf16(readout * gate)"
    )
    if mismatches:
        failures.append(f"gated: {mismatches} elements differ from bf16(readout * gate)")

    # The gate computed in the kernel (gate_rows) against float64: gate_up's output rounded to bf16 as the
    # reference's bf16 linear, the sigmoid exact. Beside it, the TTNN chain's gate (_linear + sigmoid) fed in.
    from models.tt_dit.layers.linear import _linear

    gate_ref = torch.sigmoid((down_t.double() @ wg_t.double() + bg_t.double()).bfloat16().double()).reshape(total, -1)
    gated_ref = expected * gate_ref
    in_tt, chain_tt = rows_tt(ttnn.bfloat16), rows_tt(ttnn.bfloat16)

    def fused_gate_rows():
        return kernels.readout_fused(q_tt, state_tt, w_tt, in_tt, row0=row0, frame_stride=slot, gate_rows=gate_rows)

    def chain():
        down_tt, wg_tt, bg_tt = gate_rows
        up = _linear(down_tt, wg_tt, bias=bg_tt, mesh_device=mesh_device, compute_kernel_config=ops.compute_config(mesh_device), dtype=None)
        return kernels.readout_fused(q_tt, state_tt, w_tt, chain_tt, row0=row0, frame_stride=slot, gate=ttnn.sigmoid(up))

    fused_gate_rows()
    chain()
    ttnn.synchronize_device(mesh_device)
    got = ttnn.to_torch(in_tt).reshape(total, -1)
    got_chain = ttnn.to_torch(chain_tt).reshape(total, -1)
    in_ms, chain_ms = _traced_ms(mesh_device, fused_gate_rows), _traced_ms(mesh_device, chain)
    pcc_chain, rmse_chain = _metrics(got_chain.double(), gated_ref)
    logger.info(
        f"readout with the gate in the kernel: {in_ms * 1e3:.1f} us traced per launch (gate ops + kernel "
        f"{chain_ms * 1e3:.1f} us); {int((got != got_chain).sum())} of {got.numel()} differ from the TTNN chain's "
        f"gate (chain vs float64: PCC {pcc_chain:.7f}, RMSE/std {rmse_chain:.3e})"
    )
    try:
        _check("readout_fused_kernel[gate in kernel]", got.double(), gated_ref, pcc=0.9999, rmse=0.01)
    except AssertionError as e:
        failures.append(str(e))

    # The state from state_gather, fp32 and split=True (its bf16 hi / lo): the readouts must match bitwise.
    from models.tt_dit.models.transformers.openvdn import reference_openvdn as vdn_ref

    bounds_g = [(lo - 1, hi - 1) for lo, hi in vdn_ref.window_bounds(f + 2, 1, 5)[1:-1]]
    prefix_g = _to_device(torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5, mesh_device)
    suffix_g = _to_device(torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5, mesh_device)
    la = torch.zeros(2 * 32, h * HEAD_DIM)
    la[1 : 1 + f] = torch.log(0.8 + 0.2 * torch.rand(f, h * HEAD_DIM, generator=gen))
    parts, rest = [], la
    for _ in range(3):
        parts.append(rest.bfloat16())
        rest = rest - parts[-1].float()
    la_g = _to_device(torch.stack(parts).unsqueeze(0), mesh_device, ttnn.bfloat16)
    state_g = kernels.state_gather(prefix_g, suffix_g, la_g, bounds_g, first=1)
    hi_tt, lo_tt = kernels.state_gather(prefix_g, suffix_g, la_g, bounds_g, first=1, split=True)
    kernels.readout_fused(q_tt, state_g, w_tt, in_tt, row0=row0, frame_stride=slot, gate_rows=gate_rows)
    got = ttnn.to_torch(in_tt).reshape(total, -1)
    split_tt = rows_tt(ttnn.bfloat16)

    def fused_split():
        return kernels.readout_fused(q_tt, (hi_tt, lo_tt), w_tt, split_tt, row0=row0, frame_stride=slot, gate_rows=gate_rows)

    fused_split()
    ttnn.synchronize_device(mesh_device)
    got_split = ttnn.to_torch(split_tt).reshape(total, -1)
    bad_split = int((got_split != got).sum())
    split_ms = _traced_ms(mesh_device, fused_split)
    logger.info(
        f"readout with the state pre-split: {split_ms * 1e3:.1f} us traced per launch (in-kernel split "
        f"{in_ms * 1e3:.1f} us); {bad_split} of {got.numel()} differ from the in-kernel split"
    )
    if bad_split:
        failures.append(f"pre-split state: {bad_split} elements differ from the in-kernel split")

    # The q features and gate computed ahead (ReadoutPrep, launched alone here; beside the delta solve in the block):
    # the readout from them must match the one-launch readout bitwise, gated and ungated.
    for gated, l1 in ((True, True), (False, True), (True, False)):
        prep = kernels.ReadoutPrep(
            q_tt, frames=f, row0=row0, frame_stride=slot, gate_rows=gate_rows if gated else None, l1=l1
        )
        ref_tt, post_tt = rows_tt(ttnn.bfloat16 if gated else ttnn.float32), rows_tt(ttnn.bfloat16 if gated else ttnn.float32)
        extra = dict(gate_rows=gate_rows) if gated else {}
        kernels.readout_fused(q_tt, (hi_tt, lo_tt), w_tt, ref_tt, row0=row0, frame_stride=slot, **extra)

        def post():
            return kernels.readout_fused(q_tt, (hi_tt, lo_tt), w_tt, post_tt, row0=row0, frame_stride=slot, prep=prep, **extra)

        prep.launch()
        post()
        ttnn.synchronize_device(mesh_device)
        bad_prep = int((ttnn.to_torch(post_tt) != ttnn.to_torch(ref_tt)).sum())
        prep_ms, post_ms = _traced_ms(mesh_device, prep.launch), _traced_ms(mesh_device, post)
        prep48_ms = _traced_ms(mesh_device, lambda: prep.launch(72))
        logger.info(
            f"readout prep ({'gated' if gated else 'ungated'}, {'L1' if l1 else 'DRAM'}): prep alone {prep_ms * 1e3:.1f} us on the whole grid, "
            f"{prep48_ms * 1e3:.1f} us on the 48 cores the solve leaves, "
            f"readout after it {post_ms * 1e3:.1f} us traced per launch; {bad_prep} elements differ from the one-launch readout"
        )
        if bad_prep:
            failures.append(f"readout prep ({'gated' if gated else 'ungated'}, l1={l1}): {bad_prep} elements differ")
        prep.release()

    # Small shape (the mesh test's: 3-tile frame slots, fewer units than cores): gated against the ungated kernel's
    # fp32 readout times the gate, rounded once.
    fs, slots, row0s, totals = 24, 96, 128, 2560
    q_s = _to_device(torch.randn(1, 1, totals, h * HEAD_DIM, generator=gen).bfloat16(), mesh_device, ttnn.bfloat16)
    st_s = _to_device(torch.randn(fs, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5, mesh_device)
    g_s_t = torch.sigmoid(torch.randn(1, 1, totals, h * HEAD_DIM, generator=gen)).bfloat16()
    g_s = _to_device(g_s_t, mesh_device, ttnn.bfloat16)
    o32 = ttnn.zeros([1, 1, totals, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    kernels.readout_fused(q_s, st_s, w_tt, o32, row0=row0s, frame_stride=slots)
    prod_s = ttnn.to_torch(o32).float().reshape(totals, -1) * g_s_t.float().reshape(totals, -1)
    o16 = ttnn.zeros([1, 1, totals, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    kernels.readout_fused(q_s, st_s, w_tt, o16, row0=row0s, frame_stride=slots, gate=g_s)
    got = ttnn.to_torch(o16).reshape(totals, -1)
    bad = min(int((got != prod_s.bfloat16()).sum()), int((got != _bf16_away(prod_s)).sum()))
    logger.info(f"small shape gated: {bad} of {got.numel()} differ")
    if bad:
        failures.append(f"small shape gated: {bad} differ")
    assert not failures, "; ".join(failures)


def _bf16_away(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 to nearest, ties away from zero (SFPSTOCHRND's rounding), as bf16."""
    bits = x.float().contiguous().view(torch.int32)
    return ((bits + 0x8000) & ~0xFFFF).view(torch.float32).bfloat16()


def _bf16_ulp(y: torch.Tensor) -> torch.Tensor:
    """The bf16 unit in the last place at |y| (normal range)."""
    e = torch.floor(torch.log2(y.abs().clamp(min=1e-38)))
    return torch.pow(2.0, e - 7)


def _near_tie(exact: torch.Tensor, frac: float = 1 / 16) -> torch.Tensor:
    """Whether `exact` lies within `frac` bf16 ulp of a rounding midpoint between two bf16 values."""
    ulp = _bf16_ulp(exact)
    pos = (exact.abs() / ulp) % 1.0  # position within the bf16 step, midpoint 0.5
    return (pos - 0.5).abs() < frac


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_sfpu_exhaustive(mesh_device):
    """vdn_sfpu.h's fast SiLU and sigmoid over all 65,536 bf16 inputs (the finite ones): max error vs float64 at most
    1/16 bf16 ulp before rounding, and the bf16-rounded outputs equal the library's except at near-ties (counted);
    the gate multiply bf16(a g) vs mul_binary_tile + typecast_tile on random operands."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    x = bits[torch.isfinite(bits)]
    x = x[(x == 0) | (x.abs() >= 2.0**-126)]  # no subnormals (flushed on the SFPU)
    n = x.numel()
    pad = (-n) % 1024
    xp = torch.cat([x, torch.zeros(pad)]).reshape(1, 1, -1, 32)
    x_tt = _to_device(xp, mesh_device)
    xd = x.double()
    failures = []

    def run(mode, b=None):
        return ttnn.to_torch(kernels.sfpu_probe(x_tt, b, mode)).float().reshape(-1)[:n]

    for name, mode_lib, mode_fast, mode_raw, exact in (
        ("silu", 0, 1, 1, xd * torch.sigmoid(xd)),
        ("sigmoid", 2, 3, 6, torch.sigmoid(xd)),
    ):
        lib, fast, raw = run(mode_lib), run(mode_fast), run(mode_raw)
        ok = exact.abs() >= 2.0**-100  # below, the SFPU's flushed subnormals dominate (|silu| < 1e-30 there)
        err = (raw.double() - exact).abs() / _bf16_ulp(exact)
        err_lib = (lib.double() - exact).abs() / _bf16_ulp(exact)
        worst, worst_lib = err[ok].max().item(), err_lib[ok].max().item()
        idx = torch.topk(torch.where(ok, err, torch.zeros_like(err)), 3).indices
        exact_b = exact.float().bfloat16().float()  # correctly rounded (to nearest even)
        fast_b, lib_b = fast.bfloat16().float(), lib.bfloat16().float()
        ties = _near_tie(exact)
        off = (fast_b != exact_b) & ok
        off_lib = (lib_b != exact_b) & ok
        logger.info(
            f"{name} over {int(ok.sum())} bf16 inputs (|exact| >= 2^-100): max error {worst:.4f} bf16 ulp before rounding "
            f"(library {worst_lib:.4f}); rounded outputs not the correctly rounded value at {int(off.sum())} inputs, "
            f"{int((off & ~ties).sum())} of them away from ties (library: {int(off_lib.sum())}, {int((off_lib & ~ties).sum())}); "
            f"differ from the library's rounded outputs at {int(((fast_b != lib_b) & ok).sum())}; "
            f"worst inputs {[(x[k].item(), exact[k].item(), raw[k].item()) for k in idx]}; "
            f"outside: max |error| {(raw.double() - exact).abs()[~ok].max().item():.2e} at {int((~ok).sum())} inputs"
        )
        if worst > 1 / 16:
            failures.append(f"{name}: max error {worst:.4f} bf16 ulp")
        if int((off & ~ties).sum()):
            failures.append(f"{name}: {int((off & ~ties).sum())} rounded outputs off away from ties")

    gen = torch.Generator().manual_seed(5)
    a = torch.randn(1, 1, 256, 256, generator=gen)
    g = torch.sigmoid(torch.randn(1, 1, 256, 256, generator=gen)).bfloat16().float()
    a_tt, g_tt = _to_device(a, mesh_device), _to_device(g, mesh_device)
    mine = ttnn.to_torch(kernels.sfpu_probe(a_tt, g_tt, 4)).float()
    lib = ttnn.to_torch(kernels.sfpu_probe(a_tt, g_tt, 5)).float()
    prod = a.double() * g.double()
    differ = mine != lib
    flat = [v.reshape(-1)[:6].tolist() for v in (a, g, prod, mine, lib)]
    logger.info(f"gate multiply examples (a, g, a g, mine, library): {flat}")
    logger.info(
        f"gate multiply over {a.numel()}: {int(differ.sum())} differ from mul_binary_tile + typecast_tile, "
        f"{int((differ & ~_near_tie(prod, 1 / 1024)).sum())} of them away from exact ties"
    )
    if int((differ & ~_near_tie(prod, 1 / 1024)).sum()):
        failures.append("gate multiply differs away from ties")
    assert not failures, "; ".join(failures)
