# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The fused k / v conv feature kernel (`kernels_openvdn.conv_kv_features`) vs a float64 CPU reference, at the
production per-device shape (35 read-out frames of 24 x 42 tokens in 1024-row slots of the frame-aligned layout,
2 heads, 256 channels) and the mesh tests' small one; the statistics from its L1 output; its device time in
isolation.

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


def _traced_seconds(device, run, per_trace: int = 10, replays: int = 3) -> float:
    """Device time per call of `run`: `per_trace` calls captured in a trace, replayed `replays` times."""
    run()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    for _ in range(per_trace):
        run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    start = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    seconds = (time.perf_counter() - start) / (replays * per_trace)
    ttnn.release_trace(device, trace_id)
    return seconds


@ONE_CHIP
@pytest.mark.parametrize("shape", ["production", "small", "small_wide", "production_fid2", "production_fid3"])
def test_conv_kv_kernel(mesh_device, shape, monkeypatch):
    """Shapes: the production frames (35 of 24 x 42 in 1024-row slots) and the mesh tests' small ones (37 of 6 x 14 in
    96-row slots: three tile rows a frame, the last one partly padding, tile rows spanning three image rows).
    small_wide: the small shape with inputs x 40, so the SiLU sees |x| up to ~200 (its exp range limits).
    *_fid2 / *_fid3: the low-precision options (OPENVDN_LOW_PRECISION=conv_fid2 / conv_fid3), accuracy logged, not
    asserted. OPENVDN_CONVKV_DIAGNOSE=1 logs the error by frame, row, column and channel."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    lowp = next((opt for opt in ("fid2", "fid3") if shape.endswith("_" + opt)), "")
    shape = shape.removesuffix("_" + lowp) if lowp else shape
    monkeypatch.setenv("OPENVDN_LOW_PRECISION", f"conv_{lowp}" if lowp else "")
    label = f"{shape}{'_' + lowp if lowp else ''}"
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

    k_out, v_out = kernels.conv_kv_features(
        tt["k"], tt["v"], tt["k_pages"], tt["v_pages"], frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot
    )
    failures = []
    for name, out in (("k", k_out), ("v", v_out)):
        x = raw[name][0, 0, row0:].reshape(frames + 1, slot, channels)[:frames, :s].double()
        sp, tm = weights[name]
        got = ttnn.to_torch(out).double()
        if os.environ.get("OPENVDN_CONVKV_DIAGNOSE") == "1":
            _diagnose(f"conv_kv {label}[{name}]", got, x, sp, tm, gh, gw, name == "k")
        expected = _features(x, sp, tm, gh, gw, l2=name == "k", rounded=False)
        _log_compare(
            f"conv_kv_kernel {label}[{name}] vs float64 with the reference bf16 rounding points",
            got,
            _features(x, sp, tm, gh, gw, l2=name == "k", rounded=True),
        )
        try:
            _check(f"conv_kv_kernel {label}[{name}] vs float64", got, expected, pcc=BF16_PCC, rmse=BF16_RMSE)
        except AssertionError as e:
            failures.append(str(e))
    if lowp:
        logger.info(f"conv_kv_kernel low precision (conv_{lowp}): {'; '.join(failures) or 'within the bf16 bars'}")
        return
    assert not failures, "; ".join(failures)


@ONE_CHIP
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
@pytest.mark.parametrize(
    ("debug", "only"),
    [("0", ""), ("388", "")]  # all; compute only (no DRAM reads / writes, no halo exchange: 4 + 128 + 256)
    # Each kind of core alone, also compute only and with neither SFPU work nor more than one ELWMUL per tap (9).
    + [(d, kind) for kind in ("k", "v") for d in ("0", "388", "9")]
    # v cores alone, each part switched off and combinations (SFPU 8, FPU 1, unpack volume 16, DRAM / halo / writes 388).
    + [(d, "v") for d in ("8", "1", "16", "25", "396", "389", "404", "397", "413")]
    # The low-precision fidelity options.
    + [("0", "+fid3"), ("0", "+fid2")],
)
def test_conv_kv_timing(mesh_device, debug, only, monkeypatch):
    """Device time of conv_kv_features in isolation (traced, production shape). OPENVDN_CONVKV_DEBUG bits switch parts
    off (results then wrong): 1 one ELWMUL per tap, 4 no neighbour exchange, 8 no SFPU work, 16 one 16-datum UNPACR
    per spatial tap, 128 no output writes, 256 no DRAM reads. `only`: "k" / "v" one kind of core alone, "+fid3" /
    "+fid2" the low-precision fidelity options."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

    kind, *opts = only.split("+")
    monkeypatch.setenv("OPENVDN_LOW_PRECISION", f"conv_{opts[0]}" if opts else "")
    monkeypatch.setenv("OPENVDN_CONVKV_ONLY", kind)
    monkeypatch.setenv("OPENVDN_CONVKV_DEBUG", debug)
    gen = torch.Generator().manual_seed(5)
    frames, (gh, gw), heads, slot = 35, (24, 42), 2, 1024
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

    seconds = _traced_seconds(mesh_device, run)
    logger.info(f"conv_kv traced debug={debug} only={only or 'all'}: {seconds * 1e3:.3f} ms per call (device)")


@ONE_CHIP
@pytest.mark.parametrize("device_params", [{"trace_region_size": 20_000_000}], indirect=True)
@pytest.mark.parametrize("shape", ["production", "small"])
def test_conv_kv_statistics_l1(mesh_device, shape):
    """conv_kv_features with the features left in L1 (`l1=True`) feeding `frame_statistics` (A = sym(K^T diag(beta)
    K), B = (V beta)^T K per frame and head) against the same statistics from the DRAM features, and both against
    float64 statistics of the DRAM features. Then the conv and the statistics traced, from DRAM and from L1."""
    from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels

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

    runs = (
        ("conv + statistics, dram features", dram),
        ("conv + statistics, l1 features", l1),
        ("conv only, dram features", lambda: kernels.conv_kv_features(*args, **place)),
        ("statistics only, dram features", lambda: kernels.frame_statistics(key, value, beta, beta_rows=(0, slot))),
    )
    for name, run in runs:
        logger.info(f"{name} ({shape}) traced: {_traced_seconds(mesh_device, run) * 1e3:.3f} ms per call (device)")
    # Two L1 feature buffers do not fit next to the statistics' circular buffers: this one only after the runs above.
    features = kernels.conv_kv_features(*args, **place, l1=True)
    seconds = _traced_seconds(mesh_device, lambda: kernels.frame_statistics(features, None, beta, beta_rows=(0, slot)))
    logger.info(f"statistics only, l1 features ({shape}) traced: {seconds * 1e3:.3f} ms per call (device)")
    ttnn.deallocate(features.buffer)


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
    pages = {
        name: kernels.conv_kv_pages(torch.randn(channels, 1, 5, 5) / 5, torch.randn(channels, 1, 5) / 3)
        for name in ("k", "v")
    }
    beta_t = torch.rand(1, 1, frames * slot, heads, generator=gen).bfloat16()
    place = dict(frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot)
    conv_ms = []
    for index, sub in enumerate(mesh_device.create_submeshes(ttnn.MeshShape(1, 1))):
        tt = {n: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub) for n, x in xs.items()}
        pg = {n: ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub) for n, p in pages.items()}
        beta = ttnn.from_torch(beta_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub)
        args = (tt["k"], tt["v"], pg["k"], pg["v"])
        kept = kernels.conv_kv_features(*args, **place, l1=True)
        conv = _traced_seconds(
            sub, lambda: ttnn.deallocate(kernels.conv_kv_features(*args, **place, l1=True).buffer)
        )
        stats = _traced_seconds(sub, lambda: kernels.frame_statistics(kept, None, beta, beta_rows=(0, slot)))
        ttnn.deallocate(kept.buffer)
        conv_ms.append(conv * 1e3)
        logger.info(
            f"submesh {index} (device ids {sub.get_device_ids()}): conv {conv * 1e3:.3f} ms, "
            f"statistics {stats * 1e3:.3f} ms (traced)"
        )
    conv_ms.sort()
    logger.info(f"conv per device: min {conv_ms[0]:.3f} median {conv_ms[len(conv_ms) // 2]:.3f} max {conv_ms[-1]:.3f}")
