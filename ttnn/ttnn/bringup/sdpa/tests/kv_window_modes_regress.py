# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Bit-identity regression of the sparse_sdpa fork's existing modes across a build change (pone kern D2 gate):
ROW_BFP4 + bf16 window (P's mode today), ROW_BFP4 + bfloat8_b record window, BF16 + bf16 window (KV_WINDOW), FP8_E4M3
without a window, BF16 without a window, ROW_BFP8 (window only). A standalone script (no pytest, no repo conftest), so
the same file runs against two built trees:

  REGRESS_MODE=save  REGRESS_DIR=d python kv_window_modes_regress.py   # on the build BEFORE the change: inputs + outputs
  REGRESS_MODE=check REGRESS_DIR=d python kv_window_modes_regress.py   # on the build AFTER: same inputs, outputs bit-equal

Every case also times the op (median of REGRESS_REPS synced calls, and pipelined: REGRESS_REPS calls, one sync), so the
check reports latency before / after. Opens one device (REGRESS_DEVICE, default 0). Prints one PONE_KERN_REGRESS line a
case and PONE_KERN_REGRESS_RESULT at the end; exit 1 on any difference."""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

import ttnn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("kv_window_fp8_reference", HERE / "kv_window_fp8_reference.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
_spec = importlib.util.spec_from_file_location(
    "ckv_bfp4_reference", Path(ttnn.__file__).resolve().parent / "bringup" / "ckv_bfp4_ttnn" / "tests" / "reference.py"
)
B4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B4)

K_DIM, WIN, TOPK, KC = 512, 128, 640, 128
F = ttnn.bringup.SparseKVFormat


def _ckc(fp32):
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=fp32, packer_l1_acc=False
    )


def _bits_equal(a, b) -> bool:
    """Byte-for-byte equality (NaN payloads and -0 included)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    iv = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


def _compact(idx):
    out = torch.full_like(idx, R.MASKED)
    for s in range(idx.shape[2]):
        keep = idx[0, 0, s][idx[0, 0, s] >= 0]
        out[0, 0, s, : len(keep)] = keep
    return out


def make_inputs(case):
    """Deterministic inputs of a case (saved by REGRESS_MODE=save, loaded by check: no generator drift)."""
    g = torch.Generator().manual_seed(case["seed"])
    H, S, Tw, T = case["H"], case["S"], case["Tw"], case["T"]
    q = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    win = torch.randn(Tw, K_DIM, generator=g).to(torch.bfloat16)
    x = torch.randn(T, K_DIM, generator=g) * torch.pow(2.0, torch.randint(-3, 3, (T, 1), generator=g).float())
    nw = lambda s: [WIN, 1, 17, 100, 127][s % 5]
    nt = lambda s: [0, 1, 31, 32, 200, 512][(s // 5) % 6]
    idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, nw, nt, g)
    sink = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
    d = dict(q=q, win=win, idx=idx, sink=sink)
    m = case["mode"]
    if m.startswith("row_bfp4"):
        d["rows"] = B4.encode_rows(x.bfloat16())
        if m == "row_bfp4_rec8win":
            d["win_rec8"] = B4.encode_rows(win, mbits=7)
    elif m in ("kv_window_bf16", "bf16_plain"):
        d["hist"] = x.to(torch.bfloat16)
    elif m == "fp8_plain":
        d["hist"] = R.fp8_exact(x)
    elif m == "row_bfp8":
        d["win_rec8"] = B4.encode_rows(win, mbits=7)
        d["idx"] = idx[..., :WIN].contiguous()
    return d


def _dev(t, device, dtype):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def make_call(case, d, device):
    m, Tw = case["mode"], case["Tw"]
    tq, ts = _dev(d["q"], device, ttnn.bfloat16), _dev(d["sink"].view(1, 1, 1, -1), device, ttnn.bfloat16)
    kw = dict(scale=1.0, k_chunk_size=KC, compute_kernel_config=_ckc(case["fp32"]), attention_sink=ts)
    if case["grid"]:
        kw["max_grid"] = ttnn.CoreCoord(*case["grid"])
    idx = d["idx"]
    if m in ("fp8_plain", "bf16_plain"):  # one table [window; history], top-k ids shifted, compacted
        i = idx.clone()
        top = i[..., WIN:]
        i[..., WIN:] = torch.where(top >= 0, top + Tw, top)
        idx = _compact(i)
        table = torch.cat([d["win"].float(), d["hist"].float()]).view(1, 1, -1, K_DIM)
        if m == "fp8_plain":
            table = R.fp8_exact(table)
        kv = _dev(table, device, ttnn.fp8_e4m3 if m == "fp8_plain" else ttnn.bfloat16)
        kw["kv_format"] = F.FP8_E4M3 if m == "fp8_plain" else F.BF16
    elif m == "kv_window_bf16":
        kv = _dev(d["hist"].view(1, 1, -1, K_DIM), device, ttnn.bfloat16)
        kw.update(kv_format=F.BF16, kv_window=_dev(d["win"].view(1, 1, -1, K_DIM), device, ttnn.bfloat16))
    elif m.startswith("row_bfp4"):
        kv = _dev(d["rows"].view(1, 1, -1, d["rows"].shape[-1]), device, ttnn.uint8)
        w = (
            _dev(d["win_rec8"].view(1, 1, -1, 576), device, ttnn.uint8)
            if m == "row_bfp4_rec8win"
            else _dev(d["win"].view(1, 1, -1, K_DIM), device, ttnn.bfloat16)
        )
        kw.update(kv_format=F.ROW_BFP4, kv_window=w)
    elif m == "row_bfp8":
        kv = _dev(d["win_rec8"].view(1, 1, -1, 576), device, ttnn.uint8)
        kw["kv_format"] = F.ROW_BFP8
    else:
        raise ValueError(m)
    ti = _dev(idx.to(torch.int32), device, ttnn.uint32)
    return lambda: ttnn.bringup.sparse_sdpa(tq, kv, ti, K_DIM, **kw)


def timed(call, device, reps):
    for _ in range(2):
        call()
    ttnn.synchronize_device(device)
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        call()
        ttnn.synchronize_device(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter()
    for _ in range(reps):
        call()
    ttnn.synchronize_device(device)
    return statistics.median(ts), (time.perf_counter() - t0) * 1e3 / reps


CASES = [
    # P's mode today (ROW_BFP4 + bf16 window), P's per-chip shape at chunk 5120 on 4x8 (160 rows, 64 heads, 110 cores)
    dict(id="row_bfp4_p", mode="row_bfp4", H=64, S=160, Tw=288, T=8192, fp32=True, grid=(11, 10), seed=1),
    # (H 64 throughout: the image's SFPI 7.93.0 ICEs on H 32 compute kernels, docs/sfpi_ice [M .32 05:28Z])
    dict(id="row_bfp4_d16", mode="row_bfp4", H=64, S=30, Tw=256, T=4096, fp32=False, grid=None, seed=2),
    dict(id="row_bfp4_rec8win", mode="row_bfp4_rec8win", H=64, S=60, Tw=256, T=4096, fp32=True, grid=None, seed=3),
    dict(id="kv_window_bf16_p", mode="kv_window_bf16", H=64, S=160, Tw=288, T=8192, fp32=True, grid=(11, 10), seed=4),
    dict(id="kv_window_bf16_d16", mode="kv_window_bf16", H=64, S=30, Tw=256, T=4096, fp32=False, grid=None, seed=5),
    dict(id="fp8_plain_p", mode="fp8_plain", H=64, S=160, Tw=288, T=8192, fp32=True, grid=(11, 10), seed=6),
    dict(id="fp8_plain_full", mode="fp8_plain", H=64, S=30, Tw=256, T=4096, fp32=True, grid=None, seed=7),
    dict(id="bf16_plain_p", mode="bf16_plain", H=64, S=160, Tw=288, T=8192, fp32=True, grid=(11, 10), seed=8),
    dict(id="row_bfp8_p", mode="row_bfp8", H=64, S=160, Tw=288, T=8192, fp32=True, grid=(11, 10), seed=9),
]


def main(device=None):
    """device: an open device to use (kept open), else one is opened and closed here. Returns the bad count."""
    mode, out_dir = os.environ["REGRESS_MODE"], Path(os.environ["REGRESS_DIR"])
    reps = int(os.environ.get("REGRESS_REPS", "10"))
    only = [s for s in os.environ.get("REGRESS_CASES", "").split(",") if s]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"PONE_KERN_REGRESS ttnn {ttnn.__file__} lib {os.environ.get('LD_LIBRARY_PATH')} mode {mode}", flush=True)
    own = device is None
    if own:
        device = ttnn.open_device(device_id=int(os.environ.get("REGRESS_DEVICE", "0")))
    results, bad = [], 0
    try:
        for case in CASES:
            if only and case["id"] not in only:
                continue
            f = out_dir / f"{case['id']}.pt"
            if mode == "save":
                d = make_inputs(case)
            else:
                saved = torch.load(f)
                d = saved["inputs"]
            call = make_call(case, d, device)
            try:
                out = ttnn.to_torch(call()).clone()
            except (
                RuntimeError
            ) as e:  # a kernel the toolchain cannot build (e.g. the SFPI ICE): recorded, compared across builds
                if "Failed to generate binaries" not in str(e) and "build failed" not in str(e):
                    raise
                err = str(e).splitlines()[0][:300]
                row = dict(id=case["id"], mode=mode, compile_error=err)
                if mode == "save":
                    torch.save(dict(case=case, inputs=d, compile_error=err), f)
                elif "compile_error" not in saved:
                    bad += 1  # built on the base, not on this build: a regression
                results.append(row)
                print("PONE_KERN_REGRESS " + json.dumps(row), flush=True)
                continue
            if mode == "check" and "compile_error" in saved:
                row = dict(id=case["id"], mode=mode, note="the base build could not compile this case; this build can")
                results.append(row)
                print("PONE_KERN_REGRESS " + json.dumps(row), flush=True)
                continue
            out2 = ttnn.to_torch(call()).clone()
            det = _bits_equal(out, out2)
            sync_ms, pipe_ms = timed(call, device, reps)
            row = dict(id=case["id"], mode=mode, sync_ms=round(sync_ms, 4), pipe_ms=round(pipe_ms, 4), det=det)
            if mode == "save":
                torch.save(dict(case=case, inputs=d, out=out, sync_ms=sync_ms, pipe_ms=pipe_ms), f)
            else:
                ref = saved["out"]
                same = _bits_equal(out, ref)
                nd = int((out.float() != ref.float()).any(-1).sum())
                row.update(
                    bit_equal=same,
                    rows_differ=nd,
                    base_sync_ms=round(saved["sync_ms"], 4),
                    base_pipe_ms=round(saved["pipe_ms"], 4),
                    pipe_delta_pct=round(100 * (pipe_ms / saved["pipe_ms"] - 1), 2),
                )
                bad += 0 if same else 1
            bad += 0 if det else 1
            results.append(row)
            print("PONE_KERN_REGRESS " + json.dumps(row), flush=True)
            ttnn.synchronize_device(device)
    finally:
        if own:
            ttnn.close_device(device)
    (out_dir / f"result_{mode}.json").write_text(json.dumps(results, indent=1))
    print(f"PONE_KERN_REGRESS_RESULT mode {mode} cases {len(results)} bad {bad}", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
