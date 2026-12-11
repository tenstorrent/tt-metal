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
    q features to bf16 and reads out in float64. fp32 bars. Rows outside the frames must stay zero."""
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
    out_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    base_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    def fused(lofi_lo: bool = False, batch: int = 1, skip: int = 0):
        return lambda: kernels.readout_fused(
            q_tt,
            state_tt,
            w_tt,
            out_tt,
            row0=row0,
            frame_stride=slot,
            lofi_lo=lofi_lo,
            skip=skip,
            q_batch=batch,
            w_batch=batch,
        )

    def base():  # what forward_aligned ran before: three launches and the TTNN glue around the state
        query_tt = kernels.conv_temporal_features(q_tt, None, l2=True, rows=(f, slot, row0, slot))
        state_t = ops.split_bf16(ttnn.transpose(state_tt, -2, -1), 2)
        return kernels.readout(query_tt, state_t, w_tt, base_tt, row0=row0, frame_stride=slot)

    if os.environ.get("OPENVDN_READOUT_PROFILE"):  # zones only (streaming profiler): a few plain launches
        rows_p = (
            _to_device(torch.randn(1, 1, total, HEAD_DIM, generator=gen).bfloat16(), mesh_device, ttnn.bfloat16),
            _to_device((torch.randn(HEAD_DIM, h * HEAD_DIM, generator=gen) / 11).bfloat16(), mesh_device, ttnn.bfloat16),
            _to_device(torch.randn(1, h * HEAD_DIM, generator=gen).bfloat16(), mesh_device, ttnn.bfloat16),
        )
        out_p = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        for skip in (0, 15):
            for _ in range(3):
                kernels.readout_fused(q_tt, state_tt, w_tt, out_p, row0=row0, frame_stride=slot, gate_rows=rows_p, skip=skip)
        ttnn.synchronize_device(mesh_device)
        return

    base()
    ttnn.synchronize_device(mesh_device)
    base_out =ttnn.to_torch(base_tt).double().reshape(total, -1)
    base_ms = _traced_ms(mesh_device, base)
    grid = mesh_device.compute_with_storage_grid_size()
    logger.info(f"readout base path (features + transpose/split + readout): {base_ms * 1e3:.1f} us traced per launch")
    _check("readout_base_path", base_out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)

    rt = slot // 32
    units = f * h * rt
    cores = grid.x * grid.y
    per_core, extra = divmod(units, cores)
    core_first = [i * per_core + min(i, extra) for i in range(cores)]

    def unit_errors(out: torch.Tensor) -> torch.Tensor:
        """Relative RMS error per unit u = (frame h + head) RT + rt."""
        o = out[row0 : row0 + f * slot].reshape(f, rt, 32, h, HEAD_DIM).permute(0, 3, 1, 2, 4).reshape(units, -1)
        e = expected[row0 : row0 + f * slot].reshape(f, rt, 32, h, HEAD_DIM).permute(0, 3, 1, 2, 4).reshape(units, -1)
        return (o - e).pow(2).mean(-1).sqrt() / e.pow(2).mean(-1).sqrt()

    failures = []
    # Diagnosis: without the norms the output is bf16(silu(q)) @ state^T; PCC per output column tile.
    fused(skip=2)()
    ttnn.synchronize_device(mesh_device)
    raw = ttnn.to_torch(out_tt).double().reshape(total, -1)[row0 : row0 + f * slot]
    raw = raw.reshape(f, slot, h, HEAD_DIM).permute(0, 2, 1, 3)
    raw_ref = s.bfloat16().double() @ state.double().transpose(-2, -1)
    for c in range(4):
        pcc, rmse = _metrics(raw[..., 32 * c : 32 * c + 32], raw_ref[..., 32 * c : 32 * c + 32])
        scale = (raw[..., 32 * c : 32 * c + 32] * raw_ref[..., 32 * c : 32 * c + 32]).sum() / raw_ref[..., 32 * c : 32 * c + 32].pow(2).sum()
        logger.info(f"diag no norms, column tile {c}: PCC {pcc:.7f}, RMSE/std {rmse:.2e}, fitted scale {scale.item():.4f}")

    for lofi_lo in (False, True):
        batch = 1
        tag = f"lofi_lo={lofi_lo}"
        out_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        fused(lofi_lo, batch)()
        ttnn.synchronize_device(mesh_device)
        out = ttnn.to_torch(out_tt).double().reshape(total, -1)
        fused_ms = _traced_ms(mesh_device, fused(lofi_lo, batch))
        logger.info(f"readout fused ({tag}) F{f} H{h} slot {slot}: {fused_ms * 1e3:.1f} us traced per launch, grid {grid.x}x{grid.y}")
        _log_compare(f"readout_fused ({tag}) vs base path", out, base_out)
        err = unit_errors(out)
        bad = [u for u in range(units) if err[u] > 1e-2]
        if bad:
            starts = sum(1 for u in bad if u in core_first)
            group_starts = sum(1 for u in bad if u % rt == 0)
            after_split = sum(1 for u in bad if u in core_first or u % rt == 0)
            logger.info(
                f"{tag}: {len(bad)} of {units} units off (> 1%): first of a core {starts}, first of a group "
                f"{group_starts}, after a split {after_split}; first bad {bad[:12]}, their errors "
                f"{[round(err[u].item(), 3) for u in bad[:12]]}; median error of good units {err[err <= 1e-2].median().item():.2e}"
            )
            o = out[row0 : row0 + f * slot].reshape(f, rt, 32, h, HEAD_DIM).permute(0, 3, 1, 2, 4).reshape(units, 32, HEAD_DIM)
            ex = expected[row0 : row0 + f * slot].reshape(f, rt, 32, h, HEAD_DIM).permute(0, 3, 1, 2, 4).reshape(units, 32, HEAD_DIM)
            d = (o[bad] - ex[bad]).pow(2).mean(0).sqrt()
            logger.info(f"{tag}: bad units' RMS error by row {[round(v, 2) for v in d.mean(1).tolist()]}")
            logger.info(f"{tag}: bad units' RMS error by 16-column group {[round(v, 2) for v in d.reshape(32, 8, 16).mean((0, 2)).tolist()]}")
        if not (bool((out[:row0] == 0).all()) and bool((out[row0 + f * slot :] == 0).all())):
            failures.append(f"{tag}: rows outside the frames changed")
        try:
            _check(f"readout_fused_kernel[{tag}]", out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)
        except AssertionError as e:
            failures.append(str(e))

    # Gated (the output gate on the head owners): bf16(readout * gate) must match the unfused path's rounding of the
    # same fp32 readout times the bf16 gate exactly (the stock fp32 multiply and typecast).
    gate_t = torch.sigmoid(torch.randn(1, 1, total, h * HEAD_DIM, generator=gen)).bfloat16()
    gate_tt = _to_device(gate_t, mesh_device, ttnn.bfloat16)
    out_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    fused()()
    ungated = ttnn.to_torch(out_tt).float().reshape(total, -1)
    product = ungated * gate_t.float().reshape(total, -1)
    emulated, emulated_away = product.bfloat16(), _bf16_away(product)
    gated_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    def fused_gated(gate_pass: bool, swap_nocs: bool = False, head_major: int = 0, skip: int = 0, gate_mode: int = 2):
        return lambda: kernels.readout_fused(
            q_tt,
            state_tt,
            w_tt,
            gated_tt,
            row0=row0,
            frame_stride=slot,
            gate=gate_tt,
            gate_pass=gate_pass,
            swap_nocs=swap_nocs,
            head_major=head_major,
            skip=skip,
            gate_mode=gate_mode,
        )

    for gate_mode, skip in ((3, 0), (3, 16), (2, 16)):
        swap_nocs, head_major = False, 0
        fused_gated(False, swap_nocs, head_major, skip, gate_mode)()
        ttnn.synchronize_device(mesh_device)
        gated = ttnn.to_torch(gated_tt).reshape(total, -1)
        variant_ms = _traced_ms(mesh_device, fused_gated(False, swap_nocs, head_major, skip, gate_mode))
        logger.info(
            f"readout fused gated (gate_mode={gate_mode}, skip={skip}): {variant_ms * 1e3:.1f} us "
            f"traced per launch; {int((gated != emulated).sum())} of {gated.numel()} differ from bf16(readout * gate)"
        )
    for gate_pass in (False, True):
        fused_gated(gate_pass)()
        ttnn.synchronize_device(mesh_device)
        gated = ttnn.to_torch(gated_tt).reshape(total, -1)
        mismatches = min(int((gated != emulated).sum()), int((gated != emulated_away).sum()))
        gated_ms = _traced_ms(mesh_device, fused_gated(gate_pass))
        logger.info(
            f"readout fused gated (gate_pass={gate_pass}): {gated_ms * 1e3:.1f} us traced per launch; bf16 output vs "
            f"the unfused rounding: {mismatches} of {gated.numel()} differ"
        )
        if mismatches:
            failures.append(f"gated (gate_pass={gate_pass}): {mismatches} elements differ from bf16(readout * gate)")
        try:
            _check(
                f"readout_fused_kernel[gated,gate_pass={gate_pass}]",
                gated.double(),
                expected * gate_t.double().reshape(total, -1),
                pcc=0.9999,
                rmse=0.01,
            )
        except AssertionError as e:
            failures.append(str(e))

    # The gate computed in the kernel (gate_rows) against the TTNN chain's gate (head_gate: _linear + sigmoid) fed in.
    from models.tt_dit.layers.linear import _linear

    down_t = (0.5 * torch.randn(1, 1, total, HEAD_DIM, generator=gen)).bfloat16()
    wg_t = (torch.randn(HEAD_DIM, h * HEAD_DIM, generator=gen) / HEAD_DIM**0.5).bfloat16()
    bg_t = (0.5 + 0.5 * torch.randn(1, h * HEAD_DIM, generator=gen)).bfloat16()
    down_tt = _to_device(down_t, mesh_device, ttnn.bfloat16)
    wg_tt = _to_device(wg_t, mesh_device, ttnn.bfloat16)
    bg_tt = _to_device(bg_t, mesh_device, ttnn.bfloat16)

    def chain_gate():
        up = _linear(down_tt, wg_tt, bias=bg_tt, mesh_device=mesh_device, compute_kernel_config=ops.compute_config(mesh_device), dtype=None)
        return ttnn.sigmoid(up)

    gate_chain_tt = chain_gate()
    ref_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    kernels.readout_fused(q_tt, state_tt, w_tt, ref_tt, row0=row0, frame_stride=slot, gate=gate_chain_tt, fast=False)
    in_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    def fused_gate_rows(fast: bool = True):
        return lambda: kernels.readout_fused(
            q_tt, state_tt, w_tt, in_tt, row0=row0, frame_stride=slot, gate_rows=(down_tt, wg_tt, bg_tt), fast=fast
        )

    fused_gate_rows(False)()
    ttnn.synchronize_device(mesh_device)
    ref = ttnn.to_torch(ref_tt).reshape(total, -1)
    got = ttnn.to_torch(in_tt).reshape(total, -1)
    bad = int((got != ref).sum())
    chain_ms = _traced_ms(mesh_device, lambda: kernels.readout_fused(q_tt, state_tt, w_tt, ref_tt, row0=row0, frame_stride=slot, gate=chain_gate()))
    in_ms = _traced_ms(mesh_device, fused_gate_rows(False))
    logger.info(
        f"readout with the gate in the kernel: {in_ms * 1e3:.1f} us traced per launch, vs gate ops + kernel "
        f"{chain_ms * 1e3:.1f} us; {bad} of {got.numel()} differ from the TTNN chain's gate"
    )
    if bad:
        d = (got.float() - ref.float()).abs()
        logger.info(f"gate in kernel: max |diff| {d.max().item():.3e}, mean |diff| {d.mean().item():.3e}")
        failures.append(f"gate in kernel: {bad} elements differ from the TTNN chain's gate")

    # The fast SFPU routines (vdn_sfpu.h): against float64 (q features rounded to bf16, gate_up output rounded to
    # bf16 as the reference's bf16 linear, sigmoid exact), beside the library path.
    gate_ref = torch.sigmoid((down_t.double() @ wg_t.double() + bg_t.double()).bfloat16().double()).reshape(total, -1)
    gated_ref = expected * gate_ref
    fused_gate_rows(True)()
    ttnn.synchronize_device(mesh_device)
    fast_out = ttnn.to_torch(in_tt).reshape(total, -1)
    fast_ms = _traced_ms(mesh_device, fused_gate_rows(True))
    pcc_slow, rmse_slow = _metrics(got.double(), gated_ref)
    pcc_fast, rmse_fast = _metrics(fast_out.double(), gated_ref)
    logger.info(
        f"readout, gate in kernel, fast SFPU: {fast_ms * 1e3:.1f} us traced per launch (library {in_ms * 1e3:.1f} us); "
        f"vs float64: fast PCC {pcc_fast:.7f} RMSE/std {rmse_fast:.3e}, library PCC {pcc_slow:.7f} RMSE/std "
        f"{rmse_slow:.3e}; {int((fast_out != got).sum())} of {got.numel()} differ from the library path"
    )
    try:
        _check("readout_fused_kernel[gate in kernel, fast]", fast_out.double(), gated_ref, pcc=0.9999, rmse=0.01)
    except AssertionError as e:
        failures.append(str(e))

    # The low-precision options of the readout (OPENVDN_LOW_PRECISION), one at a time and together: reported only.
    saved = os.environ.get("OPENVDN_LOW_PRECISION")
    try:
        for opts in ("pack_round", "sfpu_deg3", "sfpu_no_newton", "fid_readout", "lofi_readout",
                     "pack_round.sfpu_deg3.sfpu_no_newton.fid_readout"):  # fmt: skip
            os.environ["OPENVDN_LOW_PRECISION"] = opts
            fused_gate_rows(True)()
            ttnn.synchronize_device(mesh_device)
            lp_out = ttnn.to_torch(in_tt).reshape(total, -1)
            lp_ms = _traced_ms(mesh_device, fused_gate_rows(True))
            pcc_lp, rmse_lp = _metrics(lp_out.double(), gated_ref)
            logger.info(
                f"readout low precision [{opts}]: {lp_ms * 1e3:.1f} us traced per launch (lossless fast "
                f"{fast_ms * 1e3:.1f} us); vs float64 PCC {pcc_lp:.7f} RMSE/std {rmse_lp:.3e} (lossless {rmse_fast:.3e})"
            )
    finally:
        if saved is None:
            os.environ.pop("OPENVDN_LOW_PRECISION", None)
        else:
            os.environ["OPENVDN_LOW_PRECISION"] = saved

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
    in_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    kernels.readout_fused(q_tt, state_g, w_tt, in_tt, row0=row0, frame_stride=slot, gate_rows=(down_tt, wg_tt, bg_tt))
    got = ttnn.to_torch(in_tt).reshape(total, -1)
    split_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    def fused_split():
        return kernels.readout_fused(
            q_tt, (hi_tt, lo_tt), w_tt, split_tt, row0=row0, frame_stride=slot, gate_rows=(down_tt, wg_tt, bg_tt)
        )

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

    # Small shape (the mesh test's: 3-tile frame slots, fewer units than cores): every gate mode against the
    # ungated kernel's fp32 readout times the gate, rounded once.
    fs, slots, row0s, totals = 24, 96, 128, 2560
    q_s = _to_device(torch.randn(1, 1, totals, h * HEAD_DIM, generator=gen).bfloat16(), mesh_device, ttnn.bfloat16)
    st_s = _to_device(torch.randn(fs, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5, mesh_device)
    g_s_t = torch.sigmoid(torch.randn(1, 1, totals, h * HEAD_DIM, generator=gen)).bfloat16()
    g_s = _to_device(g_s_t, mesh_device, ttnn.bfloat16)
    o32 = ttnn.zeros([1, 1, totals, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    kernels.readout_fused(q_s, st_s, w_tt, o32, row0=row0s, frame_stride=slots)
    prod_s = ttnn.to_torch(o32).float().reshape(totals, -1) * g_s_t.float().reshape(totals, -1)
    emu_s, emu_s_away = prod_s.bfloat16(), _bf16_away(prod_s)
    for gate_mode, gate_pass in ((3, False), (2, False), (1, True)):
        o16 = ttnn.zeros([1, 1, totals, h * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        kernels.readout_fused(
            q_s, st_s, w_tt, o16, row0=row0s, frame_stride=slots, gate=g_s, gate_mode=gate_mode, gate_pass=gate_pass
        )
        got = ttnn.to_torch(o16).reshape(totals, -1)
        bad = min(int((got != emu_s).sum()), int((got != emu_s_away).sum()))
        logger.info(f"small shape gated (gate_mode={gate_mode}, gate_pass={gate_pass}): {bad} of {got.numel()} differ")
        if bad:
            failures.append(f"small shape gated (gate_mode={gate_mode}, gate_pass={gate_pass}): {bad} differ")

    # Timing probes (results not checked): the time each part adds, by leaving it out.
    for skip, what in ((1, "SiLU"), (2, "norms"), (4, "matmuls"), (8, "split SFPU"), (15, "all math")):
        probe_ms = _traced_ms(mesh_device, fused(skip=skip))
        logger.info(f"readout fused probe, without {what}: {probe_ms * 1e3:.1f} us traced per launch")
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

    # The low-precision variants (OPENVDN_LOW_PRECISION, LITE 1 degree-3 2^f, 2 no Newton step): reported; the
    # degree-3 one alone still within 1/16 ulp.
    for lite in (1, 2, 3):
        for name, mode, exact in (("silu", 1, xd * torch.sigmoid(xd)), ("sigmoid", 6, torch.sigmoid(xd))):
            got = ttnn.to_torch(kernels.sfpu_probe(x_tt, None, mode, lite)).float().reshape(-1)[:n]
            ok = exact.abs() >= 2.0**-100
            err = ((got.double() - exact).abs() / _bf16_ulp(exact))[ok]
            off = int(((got.bfloat16().float() != exact.float().bfloat16().float()) & ok).sum())
            logger.info(
                f"low precision LITE {lite} {name}: max error {err.max().item():.4f} bf16 ulp, mean {err.mean().item():.4f}; "
                f"{off} rounded outputs not the correctly rounded value"
            )
            if lite == 1 and err.max().item() > 1 / 16:
                failures.append(f"LITE {lite} {name}: max error {err.max().item():.3f} bf16 ulp")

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
    for mode, want in ((7, g), (8, 2 * a), (9, a * a), (10, a * g), (11, a.bfloat16().float())):
        got_m = ttnn.to_torch(kernels.sfpu_probe(a_tt, g_tt if mode in (7, 10) else None, mode)).float()
        logger.info(
            f"probe mode {mode}: max |got - want| {(got_m - want).abs().max().item():.3e}, "
            f"examples {[got_m.reshape(-1)[:4].tolist(), want.reshape(-1)[:4].tolist()]}"
        )
    assert not failures, "; ".join(failures)
