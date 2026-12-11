# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The fused frame-statistics kernel (stage 4: `kernels_openvdn.frame_statistics`) vs float64.

`A = sym(K^T diag(beta) K)` and `B = (V beta)^T K` per (frame, head), with K, V, beta bf16 and `V beta` rounded to
bf16 as the reference does; fp32 bars (PCC >= 0.99999, RMSE/std <= 0.5 %). The production per-device shape is 35
frames x 2 heads x 1008 tokens.

Run (one chip): pytest models/tt_dit/tests/models/openvdn/test_kernels_stats_openvdn.py -s --tb=short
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
from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels
from models.tt_dit.models.transformers.openvdn import linear_ops_openvdn as ops
from models.tt_dit.models.transformers.openvdn import reference_openvdn as ref
from models.tt_dit.utils import tensor

FP32_PCC, FP32_RMSE = 0.99999, 0.005
HEAD_DIM = 128

# OPENVDN_STATS_PROFILE=<prefix>: run under the streaming profiler, ops and zone CSVs at <prefix>_ops.csv and
# <prefix>_zones.csv (set here, before the device opens, so the job's build does not see it).
if os.environ.get("OPENVDN_STATS_PROFILE"):
    _prefix = os.environ["OPENVDN_STATS_PROFILE"]
    os.environ["TT_METAL_STREAMING_PROFILER"] = "1"
    os.environ["TT_METAL_STREAMING_PROFILER_OPS_CSV"] = f"{_prefix}_ops.csv"
    os.environ["TT_METAL_STREAMING_PROFILER_ZONE_CSV"] = f"{_prefix}_zones.csv"
    # The paths are read once per process and every test's device close rewrites them: profile one test per run.


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a, b = expected.detach().flatten().double(), out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    rmse = ((a - b).pow(2).mean().sqrt() / cov[0, 0].sqrt()).item()
    return pcc, rmse


def _check(name: str, out: torch.Tensor, expected: torch.Tensor, **details) -> None:
    pcc, rmse = _metrics(out, expected)
    passed = not math.isnan(pcc) and pcc >= FP32_PCC and rmse <= FP32_RMSE
    logger.info(f"{name}: PCC {pcc:.8f} (>= {FP32_PCC}), RMSE/std {rmse:.2e} (<= {FP32_RMSE}) {details}")
    path = os.environ.get("OPENVDN_CHECKS")
    if path:
        with open(path, "a") as f:
            for metric, value, threshold in (("pcc", pcc, FP32_PCC), ("rel_rmse", rmse, FP32_RMSE)):
                f.write(json.dumps(dict(name=name, metric=metric, value=value, threshold=threshold, passed=passed, **details)) + "\n")
    assert passed, f"{name}: PCC {pcc:.8f} < {FP32_PCC} or RMSE/std {rmse:.2e} > {FP32_RMSE}"


def _inputs(f: int, h: int, s: int, kind: str, gen: torch.Generator):
    """SiLU + L2-normalised keys as the model makes them; "correlated" keys share a per-frame direction."""
    noise = torch.randn(f, h, s, HEAD_DIM, generator=gen)
    if kind == "correlated":
        raw = torch.randn(f, h, 1, HEAD_DIM, generator=gen) + 0.5 * noise
    elif kind == "strong":
        raw = 2.0 * torch.randn(f, h, 1, HEAD_DIM, generator=gen) + 0.1 * noise
    else:
        raw = noise
    x = torch.nn.functional.silu(raw)
    key = (x / x.norm(dim=-1, keepdim=True)).bfloat16()
    value = torch.randn(f, h, s, HEAD_DIM, generator=gen).bfloat16()
    beta = torch.sigmoid(torch.randn(f, h, s, generator=gen)).bfloat16()
    return key, value, beta


def _expected(key, value, beta):
    k = key.double()
    a = (k * beta.double().unsqueeze(-1)).transpose(-1, -2) @ k
    a = 0.5 * (a + a.transpose(-1, -2))
    vb = (value * beta.unsqueeze(-1)).double()  # bf16 product, as the reference
    return a, vb.transpose(-1, -2) @ k


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    ("frames", "heads", "tokens", "kind"),
    [(35, 2, 1008, "correlated"), (35, 2, 1008, "random"), (4, 2, 1008, "strong"), (1, 2, 77, "correlated")],
    ids=["prod_correlated", "prod_random", "strong", "text77"],
)
def test_frame_stats_kernel(mesh_device, frames, heads, tokens, kind):
    gen = torch.Generator().manual_seed(7)
    key, value, beta = _inputs(frames, heads, tokens, kind, gen)
    a_ref, b_ref = _expected(key, value, beta)

    k_tt = tensor.from_torch(key, device=mesh_device, dtype=ttnn.bfloat16)
    v_tt = tensor.from_torch(value, device=mesh_device, dtype=ttnn.bfloat16)
    beta_tt = tensor.from_torch(beta.unsqueeze(-1), device=mesh_device, dtype=ttnn.bfloat16)

    a, b = kernels.frame_statistics(k_tt, v_tt, beta_tt)  # compile
    ttnn.synchronize_device(mesh_device)
    a_out, b_out = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    tag = f"F{frames} H{heads} S{tokens} {kind}"
    assert bool((a_out == a_out.transpose(-1, -2)).all()), "A not symmetric"
    _check(f"frame_stats_kernel_A[{tag}]", a_out, a_ref, shape=tag)
    _check(f"frame_stats_kernel_B[{tag}]", b_out, b_ref, shape=tag)

    # The composite it replaces, against the same float64 reference (diagnostic).
    config = ops.compute_config(mesh_device)
    a_c, b_c = ops.frame_statistics(k_tt, v_tt, beta_tt, config=config)
    for name, out, exp in (("A", ttnn.to_torch(a_c), a_ref), ("B", ttnn.to_torch(b_c), b_ref)):
        pcc, rmse = _metrics(out, exp)
        logger.info(f"frame_stats composite_{name}[{tag}]: PCC {pcc:.8f}, RMSE/std {rmse:.2e}")
    a_r, b_r = ref.frame_statistics(key, value, beta)  # the reference's fp32 path
    for name, out, exp in (("A", a_r, a_ref), ("B", b_r, b_ref)):
        pcc, rmse = _metrics(out, exp)
        logger.info(f"frame_stats reference_fp32_{name}[{tag}]: PCC {pcc:.8f}, RMSE/std {rmse:.2e}")

    # Time per launch, back to back (device-bound when the queue stays full), kernel vs composite.
    a2, b2 = kernels.frame_statistics(k_tt, v_tt, beta_tt, row_mop=True)
    assert bool((ttnn.to_torch(a2).double() == a_out).all()) and bool((ttnn.to_torch(b2).double() == b_out).all()), (
        "row MOP differs"
    )
    # All cores, units split over cores with the cross-core reduction.
    a_s, b_s = kernels.frame_statistics(k_tt, v_tt, beta_tt, spread=True)
    _check(f"frame_stats_kernel_spread_A[{tag}]", ttnn.to_torch(a_s).double(), a_ref, shape=tag)
    _check(f"frame_stats_kernel_spread_B[{tag}]", ttnn.to_torch(b_s).double(), b_ref, shape=tag)

    # Timed in this order (the profiler's op list follows it). Measured on device (job 271737): reader on NoC 1
    # instead of 0: 231 vs 138 us; 4 row tiles per read barrier instead of 1: 152 vs 138 us.
    for name, fn in (
        ("kernel", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt)),
        ("composite", lambda: ops.frame_statistics(k_tt, v_tt, beta_tt, config=config)),
        ("kernel_spread", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt, spread=True)),
        ("kernel_chunk8", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt, chunk=8)),
    ):
        reps = 20
        ttnn.synchronize_device(mesh_device)
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(mesh_device)
        ms = (time.perf_counter() - start) * 1e3 / reps
        logger.info(f"frame_stats {name} [{tag}]: {ms:.3f} ms per launch ({reps} back to back)")


def _env_variants() -> list[tuple[str, dict[str, str]]]:
    """`OPENVDN_STATS_VARIANTS="name:K=V+K2=V2 name2:"`: env settings to run the timed kernel under (default: one run,
    "default", with the environment as it is)."""
    spec = os.environ.get("OPENVDN_STATS_VARIANTS", "default:")
    out = []
    for item in spec.split():
        name, _, assigns = item.partition(":")
        out.append((name, dict(a.split("=", 1) for a in assigns.split("+") if a)))
    return out


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
def test_frame_stats_l1_kernel(mesh_device):
    """`frame_statistics` on features left in the conv cores' L1 (`conv_kv_features(..., l1=True)`), the block's
    path, at the production per-device shape (35 frames of 24 x 42 tokens in 1024-row slots, 2 heads): fp32 bars vs
    float64 statistics of the same bf16 features (`V beta` rounded to bf16, as the reference), and the device time per
    call from a traced loop, for each `OPENVDN_STATS_VARIANTS` setting."""
    gen = torch.Generator().manual_seed(31)
    frames, (gh, gw), slot, heads = 35, (24, 42), 1024, 2
    channels, s = heads * HEAD_DIM, gh * gw
    row0 = 2 * slot
    rows = row0 + (frames + 1) * slot
    tt = {}
    for name in ("k", "v"):
        x = torch.randn(1, 1, rows, channels, generator=gen).bfloat16()
        tt[name] = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        sp = torch.randn(channels, 1, 5, 5, generator=gen) / 5
        tm = torch.randn(channels, 1, 5, generator=gen) / 5**0.5
        pages = kernels.conv_kv_pages(sp, tm)
        tt[name + "_pages"] = ttnn.from_torch(pages, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    beta_t = torch.rand(1, 1, frames * slot, heads, generator=gen).bfloat16()
    beta = ttnn.from_torch(beta_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    place = dict(frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot)
    args = (tt["k"], tt["v"], tt["k_pages"], tt["v_pages"])

    key, value = kernels.conv_kv_features(*args, **place)
    k_t, v_t = ttnn.to_torch(key), ttnn.to_torch(value)  # [F, H, S, 128] bf16
    bt = beta_t[0, 0].reshape(frames, slot, heads)[:, :s].permute(0, 2, 1)  # [F, H, S]
    a_ref, b_ref = _expected(k_t, v_t, bt)
    features = kernels.conv_kv_features(*args, **place, l1=True)

    # A and B left in L1 (l1_out) feed the delta solve exactly as the DRAM ones do.
    a, b = kernels.frame_statistics(features, None, beta, beta_rows=(0, slot))
    stats = kernels.frame_statistics(features, None, beta, beta_rows=(0, slot), l1_out=True)
    _, j_dram = kernels.delta_solve(a, b, None, max_eig=1009.0)
    _, j_l1 = kernels.delta_solve(stats, None, None, max_eig=1009.0)
    if not stats.kept:
        ttnn.deallocate(stats.buffer)
    assert bool((ttnn.to_torch(j_dram) == ttnn.to_torch(j_l1)).all()), "solve from L1 statistics differs"

    def run_stats(l1_out):
        if l1_out:
            stats = kernels.frame_statistics(features, None, beta, beta_rows=(0, slot), l1_out=True)
            if not stats.kept:
                ttnn.deallocate(stats.buffer)
        else:
            kernels.frame_statistics(features, None, beta, beta_rows=(0, slot))

    for l1_out, keep in ((False, "0"), (True, "0"), (True, "1")):  # eager: host time per call
        os.environ["OPENVDN_STATS_L1_KEEP"] = keep
        run_stats(l1_out)
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(10):
            run_stats(l1_out)
        ttnn.synchronize_device(mesh_device)
        logger.info(f"frame_stats_l1 eager l1_out={l1_out} keep={keep}: {(time.perf_counter() - t0) * 1e2:.4f} ms per call")
    del os.environ["OPENVDN_STATS_L1_KEEP"]

    for name, env in _env_variants():
        l1_out = env.get("OPENVDN_STATS_TEST_L1_OUT") == "1"
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            a, b = kernels.frame_statistics(features, None, beta, beta_rows=(0, slot))
            for part, got, exp in (("A", a, a_ref), ("B", b, b_ref)):
                if "OPENVDN_STATS_SKIP" not in env:  # the timing probes compute wrong results
                    _check(f"frame_stats_l1[{name}] {part}", ttnn.to_torch(got).double(), exp)
            run_stats(l1_out)  # compile (no new binaries during capture)
            ttnn.synchronize_device(mesh_device)
            per_trace, replays = 10, 5
            trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            for _ in range(per_trace):
                run_stats(l1_out)
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(replays):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            ms = (time.perf_counter() - t0) * 1e3 / (replays * per_trace)
            ttnn.release_trace(mesh_device, trace_id)
            logger.info(f"frame_stats_l1[{name}] {env}: {ms:.4f} ms per call (traced)")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(("frames", "head0"), [(35, 12), (8, 13)], ids=["prod_rows", "pad_head"])
def test_frame_stats_kernel_rows(mesh_device, frames, head0):
    """beta read in place from the branch's token rows `[1, 1, R, 14]` (frame f at row 512 + 1024 f, this device's
    heads from column head0); a head past the 14th gives zero statistics, as the padded composite does."""
    gen = torch.Generator().manual_seed(11)
    heads, tokens, slot, row0, all_heads = 2, 1008, 1024, 512, 14
    key, value, _ = _inputs(frames, heads, tokens, "correlated", gen)
    rows = torch.sigmoid(torch.randn(row0 + frames * slot + 256, all_heads, generator=gen)).bfloat16()
    beta = torch.zeros(frames, heads, tokens, dtype=torch.bfloat16)
    for h in range(heads):
        if head0 + h < all_heads:
            for f in range(frames):
                beta[f, h] = rows[row0 + f * slot : row0 + f * slot + tokens, head0 + h]
    a_ref, b_ref = _expected(key, value, beta)

    k_tt = tensor.from_torch(key, device=mesh_device, dtype=ttnn.bfloat16)
    v_tt = tensor.from_torch(value, device=mesh_device, dtype=ttnn.bfloat16)
    rows_tt = tensor.from_torch(rows.reshape(1, 1, *rows.shape), device=mesh_device, dtype=ttnn.bfloat16)
    a, b = kernels.frame_statistics(k_tt, v_tt, rows_tt, beta_rows=(row0, slot), head0=head0)
    a_out, b_out = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    tag = f"rows F{frames} head0 {head0}"
    if head0 + 1 >= all_heads:
        assert bool((a_out[:, 1] == 0).all()) and bool((b_out[:, 1] == 0).all()), "padded head not zero"
        a_out, b_out, a_ref, b_ref = a_out[:, :1], b_out[:, :1], a_ref[:, :1], b_ref[:, :1]
    _check(f"frame_stats_kernel_rows_A[{tag}]", a_out, a_ref, shape=tag)
    _check(f"frame_stats_kernel_rows_B[{tag}]", b_out, b_ref, shape=tag)

    reps = 20
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(reps):
        kernels.frame_statistics(k_tt, v_tt, rows_tt, beta_rows=(row0, slot), head0=head0)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"frame_stats kernel_rows [{tag}]: {(time.perf_counter() - start) * 1e3 / reps:.3f} ms per launch")


def _alpha_inputs(gen: torch.Generator, frames_all: int = 37, hidden: int = 5376, channels: int = 1792):
    """Per-frame means (fp32, like the block's mean hidden state) and FrameKDAAlpha weights (bf16 projections, fp32
    bias and exp(A_log) scale), sized as the production block (one TP device's channels)."""
    mean = 0.5 * torch.randn(1, 1, frames_all, hidden, generator=gen)
    down = (torch.randn(hidden, HEAD_DIM, generator=gen) / hidden**0.5).bfloat16()
    up = (torch.randn(HEAD_DIM, channels, generator=gen) / HEAD_DIM**0.5).bfloat16()
    bias = -2.0 + 0.5 * torch.randn(1, 1, 1, channels, generator=gen)
    scale = torch.exp(0.3 * torch.randn(channels // HEAD_DIM, generator=gen)).repeat_interleave(HEAD_DIM)
    return mean, down, up, bias, scale.reshape(1, 1, 1, -1)


def _alpha_expected(mean, down, up, bias, scale):
    delta = mean.double() @ down.double() @ up.double() + bias.double()
    la = (-torch.nn.functional.softplus(delta) * scale.double()).clamp_min(math.log(1e-12))
    return la[0, 0]  # [Fm, C]


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_frame_alpha_kernel(mesh_device):
    """`kernels.frame_alpha` (alpha_from_mean, the channel partition and rows_to_heads fused) vs float64 at the
    production shape: 37 frame means, frames 1..35 read out, this device's 2 heads; la's three parts summed."""
    gen = torch.Generator().manual_seed(21)
    first, frames, heads = 1, 35, 2
    mean, down, up, bias, scale = _alpha_inputs(gen)
    la_ref = _alpha_expected(mean, down, up, bias, scale)[:, : heads * HEAD_DIM]  # [Fm, 256]
    alpha_ref = la_ref.exp()[first : first + frames].reshape(frames, heads, 1, HEAD_DIM)

    args = [
        tensor.from_torch(mean, device=mesh_device, dtype=ttnn.float32),
        tensor.from_torch(down, device=mesh_device, dtype=ttnn.bfloat16),
        tensor.from_torch(up, device=mesh_device, dtype=ttnn.bfloat16),
        tensor.from_torch(bias, device=mesh_device, dtype=ttnn.float32),
        tensor.from_torch(scale, device=mesh_device, dtype=ttnn.float32),
    ]
    alpha, la = kernels.frame_alpha(*args, first=first, frames=frames, heads=heads)
    alpha_out = ttnn.to_torch(alpha).double()
    la_out = ttnn.to_torch(la).double()[0].sum(0)[: first + frames]  # [rows, 256]
    _check("frame_alpha_kernel_alpha", alpha_out, alpha_ref, shape="F35 H2")
    _check("frame_alpha_kernel_log", la_out[first:], la_ref[first : first + frames], shape="F35 H2")

    reps = 20
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(reps):
        kernels.frame_alpha(*args, first=first, frames=frames, heads=heads)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"frame_alpha kernel: {(time.perf_counter() - start) * 1e3 / reps:.3f} ms per launch")


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_state_gather_kernel(mesh_device, text_state):
    """`kernels.state_gather` vs the reference's `gather_linear_state` (float64) at the production shape: 37 frames
    with the ends skipped (35, rebased c1 bounds), 2 heads, la given as frame_alpha's three bf16 parts."""
    gen = torch.Generator().manual_seed(22)
    total, h, first, chunk, radius = 37, 2, 1, 5, 1
    f = total - 2
    bounds = [(lo - 1, hi - 1) for lo, hi in ref.window_bounds(total, radius, chunk)[1:-1]]
    prefix = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen)
    suffix = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen)
    alpha = 0.8 + 0.2 * torch.rand(f, h, HEAD_DIM, generator=gen)
    start = torch.randn(h, HEAD_DIM, HEAD_DIM, generator=gen) if text_state else None
    expected = ref.gather_linear_state(prefix.double(), suffix.double(), alpha.double(), bounds, start)

    la = torch.zeros(2 * 32, h * HEAD_DIM)
    la[first : first + f] = torch.log(alpha).reshape(f, h * HEAD_DIM)
    parts, rest = [], la
    for _ in range(3):
        part = rest.bfloat16()
        parts.append(part)
        rest = rest - part.float()
    la_tt = tensor.from_torch(torch.stack(parts).unsqueeze(0), device=mesh_device, dtype=ttnn.bfloat16)

    def to_dev(x):
        return tensor.from_torch(x, device=mesh_device, dtype=ttnn.float32)

    args = (to_dev(prefix), to_dev(suffix), la_tt, bounds)
    text = None if start is None else to_dev(start.unsqueeze(0))
    out = kernels.state_gather(*args, first=first, text_state=text)
    tag = "text_start" if text_state else "zero_start"
    _check(f"state_gather_kernel[{tag}]", ttnn.to_torch(out).double(), expected, shape="F35 H2")

    reps = 20
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    for _ in range(reps):
        kernels.state_gather(*args, first=first, text_state=text)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"state_gather kernel [{tag}]: {(time.perf_counter() - t0) * 1e3 / reps:.3f} ms per launch")


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("frames", [35, 102])
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_frame_scan_split_kernel(mesh_device, frames, text_state):
    """`kernels.frame_scan_split` (one state tile per core, row peers exchanging every step) vs the reference's
    `run_scans` (fp32 bars, as test_frame_scan_kernel) and vs `kernels.frame_scan` on the same split transition."""
    gen = torch.Generator().manual_seed(3)
    f, h = frames, 2
    key, value, beta = _inputs(f, h, 1008, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    alpha = 0.8 + 0.2 * torch.rand(f, h, HEAD_DIM, generator=gen)
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)
    start = 0.5 * j_ref[0] if text_state else None
    prefix_ref, suffix_ref = ref.run_scans(t_ref, j_ref, start)

    def dev(x):
        return tensor.from_torch(x, device=mesh_device, dtype=ttnn.float32)

    t_tt, j_tt = dev(t_ref), dev(j_ref)
    parts = ops.split_bf16(t_tt, 2)
    start_tt = None if start is None else dev(start.unsqueeze(0))
    prefix, suffix = kernels.frame_scan_split(tuple(parts), j_tt, text_state=start_tt)
    tag = f"{'text_start' if text_state else 'zero_start'}-F{f}"
    p_out, s_out = ttnn.to_torch(prefix).double(), ttnn.to_torch(suffix).double()
    _check(f"frame_scan_split_prefix[{tag}]", p_out, prefix_ref, shape=tag)
    _check(f"frame_scan_split_suffix[{tag}]", s_out, suffix_ref, shape=tag)
    p_old, s_old = kernels.frame_scan(t_tt, j_tt, text_state=start_tt)
    for name, new, old in (("prefix", p_out, p_old), ("suffix", s_out, s_old)):
        pcc, rmse = _metrics(new, ttnn.to_torch(old).double())
        logger.info(f"frame_scan_split vs frame_scan {name} [{tag}]: PCC {pcc:.8f}, RMSE/std {rmse:.2e}")

    for name, fn in (
        ("frame_scan", lambda: kernels.frame_scan(t_tt, j_tt, text_state=start_tt)),
        ("frame_scan_split", lambda: kernels.frame_scan_split(tuple(parts), j_tt, text_state=start_tt)),
    ):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        ttnn.synchronize_device(mesh_device)
        logger.info(f"{name} [{tag}]: {(time.perf_counter() - t0) * 1e3 / 10:.3f} ms per launch")


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_delta_solve_split_transition(mesh_device):
    """`delta_solve(split_transition=True)`: hi + lo equals the fp32 transition of the plain launch (to the bf16
    split's 16 bits), the injection is unchanged."""
    gen = torch.Generator().manual_seed(9)
    key, value, beta = _inputs(35, 2, 1008, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    alpha = 0.8 + 0.2 * torch.rand(35, 2, HEAD_DIM, generator=gen)

    def dev(x):
        return tensor.from_torch(x, device=mesh_device, dtype=ttnn.float32)

    a, b, alpha_tt = dev(a_ref), dev(b_ref), dev(alpha.reshape(35, 2, 1, HEAD_DIM))
    t, j = kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0)
    (t_hi, t_lo), j2 = kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0, split_transition=True)
    assert bool((ttnn.to_torch(j) == ttnn.to_torch(j2)).all()), "injection differs"
    t32 = ttnn.to_torch(t).double()
    parts = ttnn.to_torch(t_hi).double() + ttnn.to_torch(t_lo).double()
    err = ((parts - t32).abs().max() / t32.abs().max()).item()
    logger.info(f"delta_solve split transition: max |hi + lo - t| / max |t| = {err:.2e}")
    assert err < 2.0**-14

    # The default (split in DST, converged stop) vs the split in DST with the full count vs the split through L1: all
    # vs the reference's factors.
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)
    modes = (("DST split + stop", {}), ("DST split", {"stop": False}), ("L1 split", {"dst_split": False}))
    for name, kw in modes:
        t_m, j_m = kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0, **kw)
        for part, out, exp in (("transition", t_m, t_ref), ("injection", j_m, j_ref)):
            pcc, rmse = _metrics(ttnn.to_torch(out).double(), exp)
            logger.info(f"delta_solve {name} {part} vs reference: PCC {pcc:.7f}, RMSE/std {rmse:.2e}")
    for name, kw in modes:
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(10):
            kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0, **kw)
        ttnn.synchronize_device(mesh_device)
        logger.info(f"delta_solve {name}: {(time.perf_counter() - t0) * 1e3 / 10:.3f} ms per launch")


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
def test_delta_solve_timing(mesh_device):
    """The delta solve as the block runs it (35 frames x 2 heads, correlated statistics, alpha, split transition):
    device time per call from a traced loop for each `OPENVDN_SOLVE_VARIANTS` setting (`name:K=V+K2=V2 ..`), and
    each lossless variant's outputs against the default's (bit for bit, or the max difference logged)."""
    gen = torch.Generator().manual_seed(9)
    key, value, beta = _inputs(35, 2, 1008, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    alpha = 0.8 + 0.2 * torch.rand(35, 2, HEAD_DIM, generator=gen)
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)

    def dev(x):
        return tensor.from_torch(x, device=mesh_device, dtype=ttnn.float32)

    a, b, alpha_tt = dev(a_ref), dev(b_ref), dev(alpha.reshape(35, 2, 1, HEAD_DIM))

    def run():
        return kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0, split_transition=True)

    (hi0, lo0), j0 = run()
    base = [ttnn.to_torch(x).double() for x in (hi0, lo0, j0)]
    spec = os.environ.get("OPENVDN_SOLVE_VARIANTS", "default:")
    for item in spec.split():
        name, _, assigns = item.partition(":")
        env = dict(x.split("=", 1) for x in assigns.split("+") if x)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            (hi, lo), j = run()
            if "OPENVDN_SOLVE_SKIP" not in env:
                got = [ttnn.to_torch(x).double() for x in (hi, lo, j)]
                diff = max((g - b0).abs().max().item() for g, b0 in zip(got, base))
                t = got[0] + got[1]
                pcc, rmse = _metrics(t, t_ref.double())
                pcc_j, rmse_j = _metrics(got[2], j_ref.double())
                logger.info(
                    f"delta_solve[{name}] max |diff| vs default {diff:.3e}; transition RMSE/std {rmse:.3e}, "
                    f"injection RMSE/std {rmse_j:.3e}"
                )
            ttnn.synchronize_device(mesh_device)
            per_trace, replays = 4, 5
            trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            for _ in range(per_trace):
                run()
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(replays):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            ms = (time.perf_counter() - t0) * 1e3 / (replays * per_trace)
            ttnn.release_trace(mesh_device, trace_id)
            logger.info(f"delta_solve[{name}] {env}: {ms:.4f} ms per call (traced)")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_delta_solve_joint_text(mesh_device):
    """`kernels.delta_solve(..., extra=text)`: the frames' solve (35 frames x 2 heads, with alpha) and the text
    state's (64 tokens, 2 heads, no alpha) in one launch. The frames' outputs must equal the frames-only launch bit for
    bit; the text injection must meet the text-T64 bars of test_delta_solve_kernel (INV bars vs the reference's
    Cholesky factors) and stay within the fp32 bars of the text-only launch."""
    inv_pcc, inv_rmse = 0.9998, 0.02
    gen = torch.Generator().manual_seed(9)
    h = 2

    def stats(frames, tokens):
        key, value, beta = _inputs(frames, h, tokens, "correlated", gen)
        return ref.frame_statistics(key, value, beta)

    a_ref, b_ref = stats(35, 1008)
    ta_ref, tb_ref = stats(1, 64)
    alpha = 0.8 + 0.2 * torch.rand(35, h, HEAD_DIM, generator=gen)
    _, tj_ref = ref.vdn_factor_apply(torch.ones(1, h, HEAD_DIM), ta_ref, tb_ref)

    def dev(x):
        return tensor.from_torch(x, device=mesh_device, dtype=ttnn.float32)

    a, b, ta, tb = dev(a_ref), dev(b_ref), dev(ta_ref), dev(tb_ref)
    alpha_tt = dev(alpha.reshape(35, h, 1, HEAD_DIM))
    t1, j1 = kernels.delta_solve(a, b, alpha_tt, max_eig=1.0 + 1008)
    _, tj1 = kernels.delta_solve(ta, tb, None, max_eig=1.0 + 64)
    t2, j2, tj2 = kernels.delta_solve(a, b, alpha_tt, max_eig=1.0 + 1008, extra=(ta, tb, 1.0 + 64))
    assert bool((ttnn.to_torch(t1) == ttnn.to_torch(t2)).all()), "frames' transition differs in the joint launch"
    assert bool((ttnn.to_torch(j1) == ttnn.to_torch(j2)).all()), "frames' injection differs in the joint launch"
    tj2_out = ttnn.to_torch(tj2).double()
    pcc, rmse = _metrics(tj2_out, tj_ref)
    logger.info(f"delta_solve joint text injection vs reference: PCC {pcc:.7f}, RMSE/std {rmse:.2e}")
    assert pcc >= inv_pcc and rmse <= inv_rmse
    _check("delta_solve_joint_text_vs_text_only", tj2_out, ttnn.to_torch(tj1).double(), shape="T64 H2")

    for name, fn in (
        ("frames only + text only", lambda: (kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0), kernels.delta_solve(ta, tb, None, max_eig=65.0))),
        ("joint", lambda: kernels.delta_solve(a, b, alpha_tt, max_eig=1009.0, extra=(ta, tb, 65.0))),
    ):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        ttnn.synchronize_device(mesh_device)
        logger.info(f"delta_solve {name}: {(time.perf_counter() - t0) * 1e3 / 10:.3f} ms")
