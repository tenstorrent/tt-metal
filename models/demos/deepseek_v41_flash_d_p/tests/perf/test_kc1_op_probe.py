# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""KC.1 op probe (F340 step a, mesh only, no model load): the compressor section of one KV source layer, stock
(COMPRESSOR_FUSED=off) vs the fused op (on), both COMPRESS_KV_SERVED=bfp4_rows, at the model's per-chip shapes on the
8x4: chunk 8192 (1024 rows a chip) and 5120 (640 rows a chip), ratio 2 and 1. The section is what changes:
TtCompressor.__call__ (projection + TP gather, then pool / norm / rope on off, the op on on) + TtCompressor.write
(the served compressed-KV and index-key writes): a whole chunk at a chunk-aligned start, a padded last chunk (end =
start + S - 300), a follow-up at an unaligned start (start = S + 1312) and an encoder replay (write_from = start +
1024). On: the op's records feed every one of these writes (the padded / replay cases zero p rows first). Random bf16
weights of the checkpoint's shapes.

Per case and side: host enqueue ms a call (the loop of N calls before the sync), loop ms a call (N calls, one sync:
max(host, device)), sync ms a call (each call synced). Rough accuracy: the served compressed KV (decoded records) and
index keys of on vs off after the same write (rel L2, bytes differing); determinism: on twice, the served bytes equal.
Writes KC1_OP_OUT (json, default /scratch/$USER/kc1/op_probe.json).

    DS41_COMPRESS_KV_SERVED=bfp4_rows scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_op_probe.py      (resident submit)
"""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tt import compressor as C
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

BATCH_SHARED = True  # (mesh only)
BATCH_ITEM_VARS = ("KC1_OP_N", "KC1_OP_OUT", "KC1_OP_CHUNKS")
HIDDEN = 4096


def _set(monkeypatch, **kw):
    for k, v in kw.items():
        monkeypatch.setenv(settings.env_name(k), v)
    settings.refresh()


def _ref(x, w, ratio, eps, freqs, start, end):
    """fp32 CPU reference (native) of the chunk's served rows [start / r, end / r): ckv [n, 512] and k [n, 128]."""
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import rope, rope_table

    xb = x.to(torch.bfloat16).float()
    kv = xb @ w["wkv"].t()
    if ratio == 2:
        g = xb @ w["wgate"].t()
        sm = torch.softmax(g.view(-1, 2, kv.shape[-1]), dim=1)
        pooled = (kv.view(-1, 2, kv.shape[-1]) * sm).sum(1)
    else:
        pooled = kv
    n = end // ratio - start // ratio
    pooled = pooled[:n]

    def norm(t, wt):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * wt

    lat = norm(pooled, w["norm"])
    rot = rope_table(freqs, (start // ratio + torch.arange(n)) * ratio)
    ckv = rope(lat, rot)
    k = rope(norm(lat @ w["wk"].t(), w["k_norm"]), rot)
    return ckv.float(), k.float()


@mesh_parametrize
def test_kc1_op_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables
    from models.demos.deepseek_v41_flash_d_p.tt.ccl import dealloc

    mesh = mesh_device
    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows", HISTORY_FORMAT="bfp4", COMPRESSOR_FUSED="off")
    assert settings.get("STATIC_TABLES") == "off", "the records path needs STATIC_TABLES=off"
    n_calls = int(os.environ.get("KC1_OP_N", "20"))
    chunks = [int(c) for c in os.environ.get("KC1_OP_CHUNKS", "8192,5120").split(",")]
    out = os.environ.get("KC1_OP_OUT") or f"/scratch/{os.environ.get('USER', 'x')}/kc1/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows_dims = tuple(mesh.shape)
    hd, idx = 512, 128
    cfg = SimpleNamespace(head_dim=hd, index_dim=idx, eps=1e-6)
    freqs = 10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    gen = torch.Generator().manual_seed(41)
    report = {}

    def bf(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).float()

    for chunk in chunks:
        tables = WindowTables(mesh, chunk)
        max_seq = 4 * chunk
        per = chunk // (rows_dims[0] * rows_dims[1])
        x = torch.randn(chunk, HIDDEN, generator=gen)
        xt = ttnn.from_torch(
            x.reshape(rows_dims[0], rows_dims[1], per, HIDDEN),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=rows_dims, dims=(0, 1)),
        )
        for ratio in (2, 1):
            w = {"wkv": bf(hd, HIDDEN, scale=0.02), "wk": bf(idx, hd, scale=0.05)}
            w["norm"] = (bf(hd, scale=0.1) + 1.0).to(torch.bfloat16).float()
            w["k_norm"] = (bf(idx, scale=0.1) + 1.0).to(torch.bfloat16).float()
            if ratio == 2:
                w["wgate"] = bf(hd, HIDDEN, scale=0.02)
            rope = C.CompressRope(mesh, freqs, max_seq, ratio)
            comp = C.TtCompressor(mesh, w, cfg, ratio, rope, tables, full_rows=True)
            cases = (
                ("whole", chunk, 2 * chunk, chunk),
                ("padded", chunk, 2 * chunk - 300, chunk),
                ("unaligned", chunk + 1312, 2 * chunk + 1312, chunk + 1312),
                ("replay", chunk, 2 * chunk, chunk + 1024),
            )
            for kind, start, end, lo in cases:
                case = f"c{chunk}_r{ratio}_{kind}"
                res, served = {}, {}
                for side in ("off", "on", "on2"):
                    _set(monkeypatch, COMPRESSOR_FUSED="off" if side == "off" else "on")
                    caches = C.TtCompressCaches(mesh, tables, max_seq, ratio, hd, idx)

                    def call():
                        ckv, k = comp(xt, start, end=end, write_from=lo)
                        comp.write(ckv, k, start, end, caches, write_from=lo)
                        ckv.free() if isinstance(ckv, C.FusedRecords) else dealloc(ckv)
                        dealloc(k)

                    f0 = dict(C.FUSED_STATS)
                    call()
                    ttnn.synchronize_device(mesh)
                    length = -(-end // chunk) * chunk  # (the rows past end too: they must stay zero / unwritten alike)
                    served[side] = (caches.ckv.to_host(length).float(), caches.index_k.to_host(length).float())
                    reach = {kk: C.FUSED_STATS[kk] - f0[kk] for kk in f0}
                    if side == "on2":
                        caches.free()
                        continue
                    for _ in range(3):
                        call()
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    for _ in range(n_calls):
                        call()
                    t1 = time.perf_counter()
                    ttnn.synchronize_device(mesh)
                    t2 = time.perf_counter()
                    ts = []
                    for _ in range(n_calls):
                        a = time.perf_counter()
                        call()
                        ttnn.synchronize_device(mesh)
                        ts.append(time.perf_counter() - a)
                    ts.sort()
                    res[side] = {
                        "host_ms": 1e3 * (t1 - t0) / n_calls,
                        "loop_ms": 1e3 * (t2 - t0) / n_calls,
                        "sync_ms": 1e3 * ts[len(ts) // 2],
                        "reach_first_call": reach,
                    }
                    caches.free()
                (c0, k0), (c1, k1), (c2, k2) = served["off"], served["on"], served["on2"]
                a, b = lo // ratio, end // ratio
                rc, rk = _ref(x, w, ratio, cfg.eps, freqs, start, end)
                rc, rk = rc[(lo - start) // ratio :], rk[(lo - start) // ratio :]
                ref = {}
                for s_, (cc, kk) in (("off", (c0, k0)), ("on", (c1, k1))):
                    ref[s_] = (
                        float((cc[a:b] - rc).norm() / rc.norm()),
                        float((kk[a:b] - rk).norm() / rk.norm()),
                    )
                res["vs_ref"] = ref
                rel_c = float((c0 - c1).norm() / c0.norm())
                rel_k = float((k0 - k1).norm() / k0.norm())
                det = bool(torch.equal(c1, c2) and torch.equal(k1, k2))
                diff_rows = int((c0 != c1).any(dim=-1).sum())
                # rows outside [lo / r, end / r): the same on both sides (never written, or zero), byte for byte
                out_rows = torch.ones(c0.shape[0], dtype=torch.bool)
                out_rows[a:b] = False
                outside = int(
                    (c0[out_rows] != c1[out_rows]).any(dim=-1).sum() + (k0[out_rows] != k1[out_rows]).any(dim=-1).sum()
                )
                res.update(
                    rel_ckv=rel_c,
                    rel_k=rel_k,
                    deterministic_on=det,
                    ckv_rows_differ=diff_rows,
                    rows_outside_differ=outside,
                    rows=c0.shape[0],
                )
                report[case] = res
                o, n = res["off"], res["on"]
                print(
                    f"KC1op {case}: off host {o['host_ms']:.3f} loop {o['loop_ms']:.3f} sync {o['sync_ms']:.3f} | "
                    f"on host {n['host_ms']:.3f} loop {n['loop_ms']:.3f} sync {n['sync_ms']:.3f} | gain loop "
                    f"{o['loop_ms'] - n['loop_ms']:+.3f} ms; on vs off ckv rel {rel_c:.3e} ({diff_rows}/{c0.shape[0]} "
                    f"rows differ), k rel {rel_k:.3e}; vs CPU ref (ckv, k): off {ref['off'][0]:.3e} {ref['off'][1]:.3e} on "
                    f"{ref['on'][0]:.3e} {ref['on'][1]:.3e}; rows outside the write differing {outside}; on deterministic {det}; "
                    f"reach on {n['reach_first_call']}",
                    flush=True,
                )
                for s_ in ("off", "on"):
                    for m in ("host_ms", "loop_ms", "sync_ms"):
                        metrics.record(f"kc1op_{m}_{s_}_{case}", round(res[s_][m], 4))
                with open(out, "w") as f:
                    json.dump(report, f, indent=1)
                assert det, f"{case}: the fused path is not deterministic"
                assert outside == 0, f"{case}: {outside} rows outside the written range differ on vs off"
                assert n["reach_first_call"]["served"] >= 1, f"{case}: the op's records were not served"
            comp_free = getattr(comp, "free", None)
            if comp_free:
                comp_free()
        ttnn.deallocate(xt)
    print(f"KC1op -> {out}", flush=True)
