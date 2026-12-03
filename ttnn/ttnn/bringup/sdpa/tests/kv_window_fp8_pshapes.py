# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G1 (op level, one chip) of sparse_sdpa KV_WINDOW_FP8 at P's shapes (pone kern D2), against ROW_BFP4 + bf16 window
(P's mode today) on the same inputs. Standalone (no pytest): python kv_window_fp8_pshapes.py.

P's per-chip call on 4x8 (ATTN_SP32): q [1, 64, chunk / 32, 512] bf16, the window table [carry 128 | own rows] bf16,
row s's window = rows s+1 .. s+128, top-k 512 history ids, k_chunk 128, scale 1, an attention sink, fp32 DEST, the
110-core grid (11 x 10). For chunk in PS_CHUNKS (1024, 2048, 3072, 5120) and history rows in PS_HIST (4096, 131072,
1048576): the history holds exact fp8 values (a pool of PS_POOL distinct rows tiled over T, so 1M rows need not be
generated one by one), and the same values as
- fp8 rows (the fp8 view, 512 B a row) -> KV_WINDOW_FP8,
- bfloat4_b row records (ckv_bfp4 reference encoder, 320 B a row) -> ROW_BFP4 (P today; the values quantized to bfp4),
- bf16 rows -> KV_WINDOW (bf16; the bit-exact comparator of KV_WINDOW_FP8).
Per config: KV_WINDOW_FP8 bit-equal to KV_WINDOW and to itself (2 runs); PCC of each vs float64 on the exact values
(fp8 history decoded, bf16 window); latency of each: median of PS_REPS synced calls and pipelined (PS_REPS calls, one
sync). One PONE_KERN_PS line a config (JSON), all rows to $PS_OUT/pshapes.json; exit 1 if an fp8 gate fails
(bit-equality, determinism, PCC < 0.999)."""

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

K_DIM, WIN, TOPK, KC, H, SP_TP = 512, 128, 640, 128, 64, 32
F = ttnn.bringup.SparseKVFormat


def _ints(name, default):
    return [int(x) for x in os.environ.get(name, default).split(",") if x]


def _dev(t, device, dtype):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _bits_equal(a, b) -> bool:
    iv = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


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


def main(device=None):
    """device: an open device to use (kept open), else one is opened and closed here. Returns the bad count."""
    chunks, hists = _ints("PS_CHUNKS", "1024,2048,3072,5120"), _ints("PS_HIST", "4096,131072,1048576")
    reps, pool_n = int(os.environ.get("PS_REPS", "10")), int(os.environ.get("PS_POOL", "65536"))
    with_bf16 = os.environ.get("PS_BF16", "1") == "1"
    out_dir = Path(os.environ.get("PS_OUT", "/tmp/pshapes"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"PONE_KERN_PS ttnn {ttnn.__file__} lib {os.environ.get('LD_LIBRARY_PATH')}", flush=True)
    g = torch.Generator().manual_seed(0)
    pool = R.fp8_rows(pool_n, K_DIM, g)  # exact fp8 values (bf16-exact too)
    pool_rec = B4.encode_rows(pool.bfloat16())  # [pool_n, 320] bfloat4_b records of the same values
    pool_b4 = B4.decode_rows(pool_rec).float()  # what ROW_BFP4 attends to
    ckc = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    own = device is None
    if own:
        device = ttnn.open_device(device_id=int(os.environ.get("PS_DEVICE", "0")))
    rows, bad = [], 0
    try:
        for T in hists:
            tile = (torch.arange(T) % pool_n) if T > pool_n else torch.arange(T)
            t_fp8 = _dev(pool[tile].view(1, 1, T, K_DIM), device, ttnn.fp8_e4m3)
            t_rec = _dev(pool_rec[tile].view(1, 1, T, -1), device, ttnn.uint8)
            t_b16 = _dev(pool[tile].view(1, 1, T, K_DIM).bfloat16(), device, ttnn.bfloat16) if with_bf16 else None
            for chunk in chunks:
                S = chunk // SP_TP
                Tw = WIN + S
                q = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
                win = torch.randn(Tw, K_DIM, generator=g).to(torch.bfloat16)
                idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, lambda s: WIN, lambda s: 512, g, consecutive=True)
                R.check_index_rows(idx, WIN, Tw, T)
                sink = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
                tq, ti = _dev(q, device, ttnn.bfloat16), _dev(idx.to(torch.int32), device, ttnn.uint32)
                ts, tw = _dev(sink.view(1, 1, 1, -1), device, ttnn.bfloat16), _dev(
                    win.view(1, 1, Tw, K_DIM), device, ttnn.bfloat16
                )
                kw = dict(
                    scale=1.0,
                    k_chunk_size=KC,
                    compute_kernel_config=ckc,
                    attention_sink=ts,
                    kv_window=tw,
                    max_grid=ttnn.CoreCoord(11, 10),
                )
                calls = {
                    "fp8": lambda: ttnn.bringup.sparse_sdpa(tq, t_fp8, ti, K_DIM, kv_format=F.FP8_E4M3, **kw),
                    "bfp4": lambda: ttnn.bringup.sparse_sdpa(tq, t_rec, ti, K_DIM, kv_format=F.ROW_BFP4, **kw),
                }
                if with_bf16:
                    calls["bf16"] = lambda: ttnn.bringup.sparse_sdpa(tq, t_b16, ti, K_DIM, kv_format=F.BF16, **kw)
                outs = {k: ttnn.to_torch(c()).clone() for k, c in calls.items()}
                fp8_again = ttnn.to_torch(calls["fp8"]()).clone()
                hid = idx.clone()
                hid[..., WIN:] = torch.where(hid[..., WIN:] >= 0, hid[..., WIN:] % pool_n, hid[..., WIN:])
                gold = R.golden(q, win, pool, hid, sink, WIN)
                gold_b4 = R.golden(q, win, pool_b4, hid, sink, WIN)
                row = dict(chunk=chunk, q_rows=S, hist=T, Tw=Tw)
                row["fp8_det"] = _bits_equal(outs["fp8"], fp8_again)
                row["fp8_eq_bf16"] = _bits_equal(outs["fp8"], outs["bf16"]) if with_bf16 else None
                row["fp8_pcc"] = round(R.pcc(outs["fp8"], gold), 6)
                row["fp8_rel"] = round(R.rel(outs["fp8"], gold), 5)
                row["bfp4_pcc"] = round(R.pcc(outs["bfp4"], gold), 6)  # vs the exact fp8 values: bfp4's quantization
                row["bfp4_pcc_own"] = round(R.pcc(outs["bfp4"], gold_b4), 6)  # vs its own (bfp4) values
                for k, c in calls.items():
                    s_ms, p_ms = timed(c, device, reps)
                    row[f"{k}_sync_ms"], row[f"{k}_pipe_ms"] = round(s_ms, 4), round(p_ms, 4)
                row["fp8_vs_bfp4_pipe_pct"] = round(100 * (row["fp8_pipe_ms"] / row["bfp4_pipe_ms"] - 1), 2)
                row["fp8_vs_bfp4_sync_pct"] = round(100 * (row["fp8_sync_ms"] / row["bfp4_sync_ms"] - 1), 2)
                ok = row["fp8_det"] and row["fp8_pcc"] >= 0.999 and row["fp8_eq_bf16"] in (True, None)
                row["gate"] = "PASS" if ok else "FAIL"
                bad += 0 if ok else 1
                rows.append(row)
                print("PONE_KERN_PS " + json.dumps(row), flush=True)
                for t in (tq, ti, ts, tw):
                    ttnn.deallocate(t)
            for t in (t_fp8, t_rec, t_b16):
                if t is not None:
                    ttnn.deallocate(t)
    finally:
        if own:
            ttnn.close_device(device)
    (out_dir / "pshapes.json").write_text(json.dumps(rows, indent=1))
    print(f"PONE_KERN_PS_RESULT configs {len(rows)} bad {bad}", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
