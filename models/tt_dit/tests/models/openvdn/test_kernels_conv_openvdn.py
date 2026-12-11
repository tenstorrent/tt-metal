# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The fused k / v conv feature kernel (`kernels_openvdn.conv_kv_features`, stage 4 item a1) vs a float64 CPU
reference, at the production per-device shape: 35 read-out frames of 24 x 42 tokens in 1024-row slots of the
frame-aligned layout, 2 heads (256 channels). Also times it in isolation against the two-kernel path it replaces
(`conv_spatial` + `conv_temporal_features` for k and v).

Run (one chip): pytest models/tt_dit/tests/models/openvdn/test_kernels_conv_openvdn.py -s --tb=short
"""

from __future__ import annotations

import json
import math
import os
import time

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn

BF16_PCC, BF16_RMSE = 0.9999, 0.01
ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a, b = expected.detach().flatten().double(), out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return pcc, ((a - b).pow(2).mean().sqrt() / cov[0, 0].sqrt()).item()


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


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().double()


def _features(x: torch.Tensor, sp: torch.Tensor, tm: torch.Tensor, gh: int, gw: int, l2: bool, rounded: bool):
    """x `[F, S, C]`, sp `[C, 1, 5, 5]`, tm `[C, 1, 5]` (float64) -> `[F, C / 128, S, 128]`. `rounded`: bf16 after the
    spatial conv and the temporal sum, as the reference model does in bf16."""
    f, s, c = x.shape
    vol = x.reshape(f, gh, gw, c).permute(0, 3, 1, 2)
    y = F.conv2d(vol, sp, padding=2, groups=c).permute(0, 2, 3, 1).reshape(f, s, c)
    if rounded:
        y = _bf16(y)
    yp = F.pad(y, (0, 0, 0, 0, 2, 2))
    t = sum(yp[dt : dt + f] * tm[:, 0, dt].view(1, 1, -1) for dt in range(5))
    if rounded:
        t = _bf16(t)
    t = F.silu(t)
    if rounded:
        t = _bf16(t)
    t = t.reshape(f, s, c // 128, 128)
    if l2:
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return t.permute(0, 2, 1, 3)


def _variant(x, sp, tm, gh, gw, l2, kind):
    """Plausible wrong versions of the features, to name a kernel bug from its output."""
    f, s, c = x.shape
    if kind == "no_wrap_mask":  # horizontal taps read across image rows (flattened token shift)
        y = torch.zeros_like(x)
        for i in range(5):
            for j in range(5):
                shift = (i - 2) * gw + (j - 2)
                src = torch.zeros_like(x)
                lo, hi = max(0, -shift), min(s, s - shift)
                src[:, lo:hi] = x[:, lo + shift : hi + shift]
                y = y + src * sp[:, 0, i, j].view(1, 1, -1)
        y = _bf16(y)
        yp = F.pad(y, (0, 0, 0, 0, 2, 2))
        t = F.silu(sum(yp[dt : dt + f] * tm[:, 0, dt].view(1, 1, -1) for dt in range(5))).reshape(f, s, c // 128, 128)
        if l2:
            t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return t.permute(0, 2, 1, 3)
    if kind == "sp_transposed":
        return _features(x, sp.transpose(2, 3), tm, gh, gw, l2, True)
    if kind == "tm_reversed":
        return _features(x, sp, tm.flip(-1), gh, gw, l2, True)
    if kind == "no_temporal":
        return _features(x, sp, torch.zeros_like(tm).index_fill_(2, torch.tensor([2]), 1.0), gh, gw, l2, True)
    raise ValueError(kind)


def _diagnose(name, got, x, sp, tm, gh, gw, l2):
    expected = _features(x, sp, tm, gh, gw, l2, True)
    err = (got - expected).pow(2)
    scale = expected.pow(2).mean()
    f, h, s, d = expected.shape
    by_frame = (err.mean(dim=(1, 2, 3)) / scale).sqrt()
    logger.info(f"{name} rel err by frame: " + " ".join(f"{v:.2e}" for v in by_frame.tolist()))
    by_row = (err.mean(dim=(0, 1, 3)) / scale).sqrt()  # [s]
    by_tile_row = torch.stack([by_row[32 * i : 32 * i + 32].pow(2).mean().sqrt() for i in range(math.ceil(s / 32))])
    logger.info(f"{name} rel err by tile row: " + " ".join(f"{v:.2e}" for v in by_tile_row.tolist()))
    pos = torch.arange(s)
    by_r = torch.stack([by_row[pos % 32 == r].pow(2).mean().sqrt() for r in range(32)])
    logger.info(f"{name} rel err by row in tile: " + " ".join(f"{v:.2e}" for v in by_r.tolist()))
    by_x = torch.stack([by_row[pos % gw == xx].pow(2).mean().sqrt() for xx in range(gw)])
    logger.info(f"{name} rel err by image column: " + " ".join(f"{v:.2e}" for v in by_x.tolist()))
    by_ch = (err.mean(dim=(0, 1, 2)) / scale).sqrt()
    logger.info(f"{name} rel err by channel: " + " ".join(f"{v:.2e}" for v in by_ch.tolist()))
    logger.info(f"{name} rel err by head: " + " ".join(f"{v:.2e}" for v in (err.mean(dim=(0, 2, 3)) / scale).sqrt().tolist()))
    for kind in ("no_wrap_mask", "sp_transposed", "tm_reversed", "no_temporal"):
        _log_compare(f"{name} vs variant {kind}", got, _variant(x, sp, tm, gh, gw, l2, kind))


@ONE_CHIP
@pytest.mark.parametrize(
    ("version", "mask", "shape"),
    [
        ("2", "2", shape)
        for shape in (
            "production",
            "small",
            "small_wide",
            "production_fid2",
            "production_streams",
            "small_streams",
            "small_wide_streams",
        )
    ],
)
def test_conv_kv_kernel(mesh_device, version, mask, shape, monkeypatch):
    """mask 0 (debug: wrapped rows left in) is checked against the unmasked variant. Shapes: the production frames
    (35 of 24 x 42 in 1024-row slots) and the mesh tests' small ones (37 of 6 x 14 in 96-row slots: three tile rows
    a frame, the last one partly padding, tile rows spanning three image rows). small_wide: the small shape with
    inputs x 40, so the SiLU sees |x| up to ~200 (its exp range limits). production_fid2: the low-precision option
    (OPENVDN_LOW_PRECISION=conv_fid2), accuracy logged, not asserted."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    fid2 = shape.endswith("_fid2")
    shape = shape.removesuffix("_fid2")
    streams = shape.endswith("_streams")
    shape = shape.removesuffix("_streams")
    monkeypatch.setenv("OPENVDN_CONVKV_LAYOUT", "streams" if streams else "rows")
    monkeypatch.setenv("OPENVDN_LOW_PRECISION", "conv_fid2" if fid2 else "")
    monkeypatch.setenv("OPENVDN_CONVKV", version)
    monkeypatch.setenv("OPENVDN_CONVKV_MASK", mask)
    version = f"{version}m{mask}{shape}{'_streams' if streams else ''}{'_fid2' if fid2 else ''}"
    gen = torch.Generator().manual_seed(23)
    frames, (gh, gw), slot = (35, (24, 42), 1024) if shape == "production" else (37, (6, 14), 96)
    heads = 2
    channels, s = heads * 128, gh * gw
    row0 = 2 * slot  # frame-aligned layout: a prompt slot and the skipped frame 0 come first
    rows = row0 + (frames + 1) * slot
    raw = {}
    weights = {}
    for name in ("k", "v"):
        # Garbage in the slots' pad rows and outside the frames: the kernel must not read it.
        raw[name] = (torch.randn(1, 1, rows, channels, generator=gen) * (40 if shape == "small_wide" else 1)).bfloat16()
        sp = (torch.randn(channels, 1, 5, 5, generator=gen) / 5).bfloat16().double()
        tm = (torch.randn(channels, 1, 5, generator=gen) / 5**0.5).bfloat16().double()
        weights[name] = (sp, tm)

    tt = {}
    for name in ("k", "v"):
        tt[name] = ttnn.from_torch(raw[name], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        sp, tm = weights[name]
        pages = kernels.conv_kv_pages(sp.float(), tm.float())
        tt[name + "_pages"] = ttnn.from_torch(pages, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    def run():
        return kernels.conv_kv_features(
            tt["k"],
            tt["v"],
            tt["k_pages"],
            tt["v_pages"],
            frames=frames,
            frame_size=(gh, gw),
            row0=row0,
            frame_stride=slot,
        )

    k_out, v_out = run()  # compile
    ttnn.synchronize_device(mesh_device)
    failures = []
    for name, out in (("k", k_out), ("v", v_out)):
        x = raw[name][0, 0, row0:].reshape(frames + 1, slot, channels)[:frames, :s].double()
        sp, tm = weights[name]
        got = ttnn.to_torch(out).double()
        if os.environ.get("OPENVDN_CONVKV_DIAGNOSE", "1") == "1":
            _diagnose(f"conv_kv v{version}[{name}]", got, x, sp, tm, gh, gw, name == "k")
        for rounded in (False, True):
            if mask == "0":
                expected = _variant(x, sp, tm, gh, gw, name == "k", "no_wrap_mask")
            else:
                expected = _features(x, sp, tm, gh, gw, l2=name == "k", rounded=rounded)
            label = f"conv_kv_kernel v{version}[{name}] vs float64{' with the reference bf16 rounding points' if rounded else ''}"
            if rounded:
                _log_compare(label, got, expected)
            else:
                try:
                    _check(label, got, expected, pcc=BF16_PCC, rmse=BF16_RMSE)
                except AssertionError as e:
                    failures.append(str(e))

    iters = 20
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(iters):
        run()
    ttnn.synchronize_device(mesh_device)
    fused = (time.perf_counter() - start) / iters
    logger.info(f"conv_kv_features v{version} k+v F{frames} H{heads} {gh}x{gw}: {fused * 1e3:.3f} ms per call ({iters} queued calls)")

    # The two-kernel path it replaces, per tensor: spatial conv to fp32 head layout, then temporal + SiLU (+ L2).
    old = {}
    for name in ("k", "v"):
        sp, tm = weights[name]
        sp_rows = sp.reshape(channels, 25).T.reshape(25, 1, 1, channels).expand(25, 1, 32, channels).contiguous()
        tm_rows = tm.reshape(channels, 5).T.reshape(5, 1, 1, channels).expand(5, 1, 32, channels).contiguous()
        old[name] = (
            ttnn.from_torch(sp_rows.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device),
            ttnn.from_torch(tm_rows.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device),
        )

    def run_old():
        outs = []
        for name in ("k", "v"):
            y = kernels.conv_spatial(
                tt[name], old[name][0], frames=frames, frame_size=(gh, gw), kernel=5, row0=row0, frame_stride=slot
            )
            outs.append(kernels.conv_temporal_features(y, old[name][1], l2=name == "k"))
        return outs

    k_old, v_old = run_old()
    ttnn.synchronize_device(mesh_device)
    _log_compare("conv_kv_kernel[k] vs the two-kernel path", ttnn.to_torch(k_out).double(), ttnn.to_torch(k_old).double())
    _log_compare("conv_kv_kernel[v] vs the two-kernel path", ttnn.to_torch(v_out).double(), ttnn.to_torch(v_old).double())
    old_iters = 3
    start = time.perf_counter()
    for _ in range(old_iters):
        run_old()
    ttnn.synchronize_device(mesh_device)
    previous = (time.perf_counter() - start) / old_iters
    logger.info(f"two-kernel path k+v: {previous * 1e3:.3f} ms per call; fused speedup {previous / fused:.1f}x")
    if fid2:
        logger.info(f"conv_kv_kernel low precision (conv_fid2): {'; '.join(failures) or 'within the bf16 bars'}")
        return
    assert not failures, "; ".join(failures)


@ONE_CHIP
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
@pytest.mark.parametrize(
    ("mask", "debug", "noc", "frames", "only"),
    [
        ("2", "0", "0", 35, ""),
        ("2", "388", "0", 35, ""),  # compute only (no DRAM reads/writes, no halo)
    ]
    # Each kind of core alone (job 272912): v 0.259 (= compute only; no SFPU + one ELWMUL 0.208, + tiny unpacks
    # 0.165, without DRAM / halo then 0.050); k 0.274 (no halo exchange 0.230, no DRAM reads 0.245, compute only
    # 0.225).
    + [("2", d, "0", 35, kind) for kind in ("v", "k") for d in ("0", "388", "9")]
    # The low-precision two-phase FPU (OPENVDN_LOW_PRECISION=conv_fid2), all / one kind of core.
    + [("2", d, "0", 35, kind) for kind in ("+fid2", "v+fid2", "k+fid2") for d in ("0", "388")]
    # The stream layout: all, k cores alone, compute only.
    + [("2", d, "0", 35, kind) for kind in ("+streams", "k+streams") for d in ("0", "388")]
    + [("2", d, "0", 35, "k+streams") for d in ("8", "9", "1", "8192")]
    + [("2", "0", "0", 35, "v+streams")],
)
def test_conv_kv_timing(mesh_device, mask, debug, noc, frames, only, monkeypatch):
    """Device time of conv_kv_features in isolation: 10 calls in a trace, replayed 3 times (no host time). With
    OPENVDN_CONVKV_DEBUG bits parts are switched off for the timing (1 no ELWMUL, 2 one UNPACR per tap, 4 no
    neighbour exchange, 8 no SFPU); results are then wrong. `only`: k or v cores alone."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    # "v+fid2": v cores alone, low-precision two-phase FPU; "+streams": the stream layout.
    kind, *opts = only.split("+")
    monkeypatch.setenv("OPENVDN_LOW_PRECISION", "conv_fid2" if "fid2" in opts else "")
    monkeypatch.setenv("OPENVDN_CONVKV_LAYOUT", "streams" if "streams" in opts else "rows")
    monkeypatch.setenv("OPENVDN_CONVKV_ONLY", kind)
    monkeypatch.setenv("OPENVDN_CONVKV_MASK", mask)
    monkeypatch.setenv("OPENVDN_CONVKV_NOC", noc)
    monkeypatch.setenv("OPENVDN_CONVKV_DEBUG", debug)
    gen = torch.Generator().manual_seed(5)
    (gh, gw), heads, slot = (24, 42), 2, 1024
    channels = heads * 128
    row0 = 2 * slot
    rows = row0 + (frames + 1) * slot
    tt = {}
    for name in ("k", "v"):
        x = torch.randn(1, 1, rows, channels, generator=gen)
        tt[name] = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        sp, tm = torch.randn(channels, 1, 5, 5, generator=gen) / 5, torch.randn(channels, 1, 5, generator=gen) / 3
        pages = kernels.conv_kv_pages(sp, tm)
        tt[name + "_pages"] = ttnn.from_torch(pages, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)

    outs = tuple(
        ttnn.empty([frames, heads, gh * gw, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(2)
    )

    def run():
        kernels.conv_kv_features(
            tt["k"],
            tt["v"],
            tt["k_pages"],
            tt["v_pages"],
            frames=frames,
            frame_size=(gh, gw),
            row0=row0,
            frame_stride=slot,
            out=outs,
        )

    run()
    ttnn.synchronize_device(mesh_device)
    # OPENVDN_TIMING_CALLS=1: one call per trace, one replay (for profiler captures: fewer zone records).
    per_trace = int(os.environ.get("OPENVDN_TIMING_CALLS", "10"))
    replays = 3 if per_trace > 1 else 1
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(per_trace):
        run()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    start = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    seconds = (time.perf_counter() - start) / (replays * per_trace)
    ttnn.release_trace(mesh_device, trace_id)
    logger.info(
        f"conv_kv traced mask={mask} debug={debug} noc={noc} frames={frames} only={only or 'all'}: "
        f"{seconds * 1e3:.3f} ms per call (device)"
    )
    _dump_disassembly("conv_kv2_compute", f"debug{debug}")


@ONE_CHIP
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
@pytest.mark.parametrize("shape", ["production", "small", "production_streams", "small_streams"])
def test_conv_kv_statistics_l1(mesh_device, shape, monkeypatch):
    """conv_kv_features with the features left in L1 (`l1=True`) feeding `frame_statistics` (A = sym(K^T diag(beta)
    K), B = (V beta)^T K per frame and head) against the same statistics from the DRAM features, and both against
    float64 statistics of the DRAM features. Then both pipelines (conv + statistics) traced. *_streams: the stream
    layout (OPENVDN_CONVKV_LAYOUT=streams)."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    monkeypatch.setenv("OPENVDN_CONVKV_LAYOUT", "streams" if shape.endswith("_streams") else "rows")
    shape = shape.removesuffix("_streams")

    gen = torch.Generator().manual_seed(31)
    frames, (gh, gw), slot = (35, (24, 42), 1024) if shape == "production" else (37, (6, 14), 96)
    heads = 2
    channels, s = heads * 128, gh * gw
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
    # beta as the branch's token rows [1, 1, R, H]: frame f at rows f slot .., pad rows garbage.
    beta_t = torch.rand(1, 1, frames * slot, heads, generator=gen).bfloat16()
    beta = ttnn.from_torch(beta_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    place = dict(frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot)
    args = (tt["k"], tt["v"], tt["k_pages"], tt["v_pages"])

    def dram():
        key, value = kernels.conv_kv_features(*args, **place)
        return kernels.frame_statistics(key, value, beta, beta_rows=(0, slot))

    def l1():
        features = kernels.conv_kv_features(*args, **place, l1=True)
        a, b = kernels.frame_statistics(features, None, beta, beta_rows=(0, slot))
        ttnn.deallocate(features.buffer)
        return a, b

    key, value = kernels.conv_kv_features(*args, **place)
    k_t, v_t = ttnn.to_torch(key).double(), ttnn.to_torch(value).double()  # [F, H, S, 128]
    bt = beta_t[0, 0].reshape(frames, slot, heads)[:, :s].permute(0, 2, 1).double().unsqueeze(-1)  # [F, H, S, 1]
    a_ref = k_t.transpose(-1, -2) @ (bt * k_t)
    b_ref = (bt * v_t).transpose(-1, -2) @ k_t
    a_dram, b_dram = (ttnn.to_torch(t).double() for t in dram())
    a_l1, b_l1 = (ttnn.to_torch(t).double() for t in l1())
    for name, got, ref in (("A", a_l1, a_ref), ("B", b_l1, b_ref)):
        _check(f"statistics from L1 features {shape} {name} vs float64", got, ref, pcc=BF16_PCC, rmse=BF16_RMSE)
    _log_compare(f"statistics {shape} A: L1 vs DRAM features", a_l1, a_dram)
    _log_compare(f"statistics {shape} B: L1 vs DRAM features", b_l1, b_dram)
    _log_compare(f"statistics {shape} A from DRAM vs float64", a_dram, a_ref)
    logger.info(f"statistics {shape}: max |A_l1 - A_dram| {(a_l1 - a_dram).abs().max().item():.3e}")

    kept = None  # features made once for the statistics-only runs, after the runs that allocate their own

    def stats_l1():
        nonlocal kept
        if kept is None:
            kept = kernels.conv_kv_features(*args, **place, l1=True)
        kernels.frame_statistics(kept, None, beta, beta_rows=(0, slot))

    runs = (
        ("conv + statistics, dram features", dram),
        ("conv + statistics, l1 features", l1),
        ("conv only, dram features", lambda: kernels.conv_kv_features(*args, **place)),
        ("conv only, l1 features", lambda: ttnn.deallocate(kernels.conv_kv_features(*args, **place, l1=True).buffer)),
        ("statistics only, dram features", lambda: kernels.frame_statistics(key, value, beta, beta_rows=(0, slot))),
        ("statistics only, l1 features", stats_l1),
    )
    for spread, batch in (("0", "1"),):

        def stats_variant(spread=spread, batch=batch):
            os.environ["OPENVDN_STATS_L1_SPREAD"], os.environ["OPENVDN_STATS_L1_BATCH"] = spread, batch
            try:
                stats_l1()
            finally:
                del os.environ["OPENVDN_STATS_L1_SPREAD"], os.environ["OPENVDN_STATS_L1_BATCH"]

        runs += ((f"statistics only, l1 features, spread {spread} batch {batch}", stats_variant),)
    for name, run in runs:
        run()
        ttnn.synchronize_device(mesh_device)
        per_trace, replays = 10, 3
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        for _ in range(per_trace):
            run()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        start = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        seconds = (time.perf_counter() - start) / (replays * per_trace)
        ttnn.release_trace(mesh_device, trace_id)
        logger.info(f"{name} ({shape}) traced: {seconds * 1e3:.3f} ms per call (device)")


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
def test_conv_kv_timing_per_device(mesh_device):
    """conv_kv_features (L1 output) and the statistics from it, traced, on each device of the mesh alone (1x1
    submeshes, one after the other): the per-device spread of the kernel time without the rest of the block."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    gen = torch.Generator().manual_seed(5)
    frames, (gh, gw), heads, slot = 35, (24, 42), 2, 1024
    channels = heads * 128
    row0 = 2 * slot
    rows = row0 + (frames + 1) * slot
    xs = {name: torch.randn(1, 1, rows, channels, generator=gen).bfloat16() for name in ("k", "v")}
    pages = {name: kernels.conv_kv_pages(torch.randn(channels, 1, 5, 5) / 5, torch.randn(channels, 1, 5) / 3) for name in ("k", "v")}
    beta_t = torch.rand(1, 1, frames * slot, heads, generator=gen).bfloat16()
    place = dict(frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot)
    results = []
    for index, sub in enumerate(mesh_device.create_submeshes(ttnn.MeshShape(1, 1))):
        tt = {n: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub) for n, x in xs.items()}
        pg = {n: ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub) for n, p in pages.items()}
        beta = ttnn.from_torch(beta_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub)
        args = (tt["k"], tt["v"], pg["k"], pg["v"])
        kept = kernels.conv_kv_features(*args, **place, l1=True)

        def conv():
            ttnn.deallocate(kernels.conv_kv_features(*args, **place, l1=True).buffer)

        def stats():
            kernels.frame_statistics(kept, None, beta, beta_rows=(0, slot))

        times = []
        for run in (conv, stats):
            run()
            ttnn.synchronize_device(sub)
            trace_id = ttnn.begin_trace_capture(sub, cq_id=0)
            for _ in range(10):
                run()
            ttnn.end_trace_capture(sub, trace_id, cq_id=0)
            ttnn.execute_trace(sub, trace_id, cq_id=0, blocking=True)
            start = time.perf_counter()
            for _ in range(3):
                ttnn.execute_trace(sub, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(sub)
            times.append((time.perf_counter() - start) / 30)
            ttnn.release_trace(sub, trace_id)
        ttnn.deallocate(kept.buffer)
        results.append(times)
        logger.info(f"submesh {index} (device ids {sub.get_device_ids()}): conv {times[0] * 1e3:.3f} ms, statistics {times[1] * 1e3:.3f} ms (traced)")
    conv_ms = sorted(t[0] * 1e3 for t in results)
    logger.info(f"conv per device: min {conv_ms[0]:.3f} median {conv_ms[len(conv_ms) // 2]:.3f} max {conv_ms[-1]:.3f} ms")


def _dump_disassembly(kernel: str, tag: str) -> None:
    """With OPENVDN_DISASM=<dir>: objdump of the kernel's compiled TRISC ELFs into <dir> (instruction counts)."""
    out = os.environ.get("OPENVDN_DISASM")
    cache = os.environ.get("TT_METAL_CACHE")
    if not out or not cache:
        return
    import glob
    import subprocess

    objdump = "runtime/sfpi/compiler/bin/riscv-tt-elf-objdump"
    os.makedirs(out, exist_ok=True)
    for elf in sorted(glob.glob(f"{cache}/**/kernels/{kernel}/*/trisc*/*.elf", recursive=True)):
        parts = elf.split("/")
        name = f"{parts[-3]}_{parts[-2]}.txt"  # first dumped under the tag of the test that compiled it
        if os.path.exists(f"{out}/{name}"):
            continue
        with open(f"{out}/{name}", "w") as fh:
            subprocess.run([objdump, "-d", "-C", elf], stdout=fh, stderr=subprocess.STDOUT, check=False)
        logger.info(f"disassembly ({tag}) {elf} -> {out}/{name}")
