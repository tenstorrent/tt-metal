# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.6b: ttnn.bringup.sparse_sdpa after its re-sync to main d8954a394ca (#64435 split-K, #66807 q in L1, #67309 L1
output + sub_core_grids, #63711 / #65585 / #66705 sparse ring) at this model's shapes on the held mesh (0 model loads:
the resident runner's held model is used only for its attention objects' sink, compute config, heads and query rows;
no layer runs).

The fork has no DeepSeek-V4.1 case in tests/cases.py, so this test makes the model's own call forms (the arguments of
TtWindowAttention._sdpa, TtSparseAttention._sdpa, packed_onecall.sdpa_lanes, packed_glued._window: the model's sink,
compute config, scale 1, k_chunk 128, 11 x 10 max_grid), random inputs from fixed seeds, replicated on every chip:
    win_bf16      a window-only layer: the bf16 region [carry 128 | q_rows] (BF16 kv), [window 128] lists
    kvw_bf16      a compressed layer: BF16 history + bf16 kv_window (KV_WINDOW), [window 128 | top-k 512] lists
    row_bfp4      ROW_BFP4 history records (ttnn.bringup.ckv_bfp4) + bf16 kv_window
    lanes_map     ROW_BFP4 + kv_lanes (4 lanes, chip c reads lane c % 4) + kv_lane_map_runtime (PB.9G)
    lanes_rows    ROW_BFP4 + kv_lanes + kv_lane_rows (each chip's query rows split over two lanes, PB.7B)
Partial windows (the first query rows of a chunk at start < 128) and top-k sentinel tails of every length class are
in every list. Checks: every chip vs a float64 torch golden on the values the device reads (the bfp4-rounded history
for ROW_BFP4), metric sdpa_rel_<form> (rel L2, worst chip; a sanity bound, not a gate); 3 calls bit-identical
(determinism); the per-chip output hashed into SDPA_DUMP (json); with SDPA_BASE (an earlier dump, e.g. the pre-sync
build's) every hash compared: metric sdpa_hash_mismatch (0 = bit-identical before vs after). Also the host time of a
cached call and the device time a call (SDPA_REPS calls between syncs). SDPA_ROWS: query rows a chip (default the held
model's, chunk / chips; 256 = an 8192 chunk on the 8x4).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "SDPA_DUMP=/tmp/sdpa_after.json \\
        SDPA_BASE=/tmp/sdpa_before.json scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_sdpa_resync.py"
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("SDPA_DUMP", "SDPA_BASE", "SDPA_REPS", "SDPA_FORMS", "SDPA_ROWS")
K_DIM, WIN, TOPK_TOTAL, KC = 512, 128, 640, 128
HIST = 8192  # history rows of the table (any count: interleaved kv keeps T out of the program key)
LANES = 4
KV_ROWS_WORDS = 17
SANITY_REL = 0.05  # garbage detector only (bf16 attention lands ~0.003-0.01 from float64)


def _digest(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:16]


def _lists(S_rows: int, seed: int, top: bool):
    """[window 128 | top-k 512] (or [window 128]) index rows: query s's window = region rows s+1 .. s+128 (a band; the
    first rows of a chunk at start < 128 get a partial window, sentinel tail); top-k distinct history rows with a
    sentinel tail of every length class (0, 1, 31, 32, 200, 511, 512 keys)."""
    g = torch.Generator().manual_seed(seed)
    width = TOPK_TOTAL if top else WIN
    idx = torch.full((1, 1, S_rows, width), -1, dtype=torch.int64)
    counts = [512, 0, 1, 31, 32, 200, 511, 448]
    for s in range(S_rows):
        nw = WIN if s % 5 else max(1, (s * 13) % WIN)  # every fifth row a partial window
        idx[0, 0, s, :nw] = torch.arange(s + 1 + WIN - nw, s + 1 + WIN)
        if top:
            k = counts[s % len(counts)]
            idx[0, 0, s, WIN : WIN + k] = torch.randperm(HIST, generator=g)[:k]
    return idx


def _golden(q, region, hist, idx, sink):
    """float64: per query the window keys from the region and the top-k keys from the history, sink in the
    denominator (scale 1: the softmax scale is folded into q)."""
    q = q.double()[0]  # [H, S, D]
    keys = [region.double()] + ([hist.double()] if hist is not None else [])
    i = idx[0, 0]
    win = i[:, :WIN]
    sel_w = keys[0][win.clamp(min=0)]
    valid = [win >= 0]
    sel = [sel_w]
    if hist is not None:
        top = i[:, WIN:]
        sel.append(keys[1][top.clamp(min=0)])
        valid.append(top >= 0)
    sel = torch.cat(sel, 1)  # [S, W, D]
    valid = torch.cat(valid, 1)
    sc = torch.einsum("hsk,swk->hsw", q, sel).masked_fill(~valid[None], float("-inf"))
    sk = sink.double().view(-1, 1, 1)
    m = torch.maximum(sc.amax(-1, keepdim=True), sk)
    p = torch.exp(sc - m)
    den = p.sum(-1, keepdim=True) + torch.exp(sk - m)
    return (torch.einsum("hsw,swv->hsv", p, sel) / den)[None]


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@mesh_parametrize(timeout_s=3600)
def test_sdpa_resync(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.attention import SDPA_K_CHUNK
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

    assert SDPA_K_CHUNK == KC
    forms = os.environ.get("SDPA_FORMS", "win_bf16,kvw_bf16,row_bfp4,lanes_map,lanes_rows").split(",")
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    att = None
    for b in model.blocks.values():
        a = getattr(b, "attention", None)
        if a is not None and getattr(a, "sink", None) is not None:
            att = a
            break
    assert att is not None, "no attention with a sink in the held model"
    n = int(mesh.get_num_devices())
    H = int(att.sink.shape[-1])
    S_rows = int(os.environ.get("SDPA_ROWS") or att.geo.q_rows)  # e.g. 256: an 8192 chunk on 32 chips
    sink = ttnn.to_torch(ttnn.get_device_tensors(att.sink)[0]).reshape(-1)
    mg = max_grid(mesh)
    print(f"SDPA shapes: H {H}, query rows a chip {S_rows}, chips {n}, max_grid {mg}, ckc {att.ckc}")

    def rep(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    g = torch.Generator().manual_seed(1606)
    q = (torch.randn(1, H, S_rows, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    region = torch.randn(WIN + S_rows, K_DIM, generator=g).to(torch.bfloat16)
    hists = [
        (
            torch.randn(HIST, K_DIM, generator=g) * torch.pow(2.0, torch.randint(-3, 3, (HIST, 1), generator=g).float())
        ).to(torch.bfloat16)
        for _ in range(LANES)
    ]
    idx_w, idx_t = _lists(S_rows, 7, top=False), _lists(S_rows, 8, top=True)
    tq = rep(q, ttnn.bfloat16)
    tr = rep(region.view(1, 1, -1, K_DIM), ttnn.bfloat16)
    th = rep(hists[0].view(1, 1, -1, K_DIM), ttnn.bfloat16)
    tiw = rep(idx_w.to(torch.int32), ttnn.uint32)
    tit = rep(idx_t.to(torch.int32), ttnn.uint32)
    # ROW_BFP4 history records per lane (ckv_bfp4, the model's packer) and their bf16 values (the golden's keys)
    recs, rounded = [], []
    for hst in hists:
        rec = rep(torch.zeros(1, 1, HIST, 320, dtype=torch.uint8), ttnn.uint8)
        tiles = rep(hst.view(1, 1, -1, K_DIM), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        r = ttnn.bringup.ckv_bfp4(tiles, rec, 0, rounded=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rounded.append(ttnn.to_torch(ttnn.get_device_tensors(r)[0]).reshape(HIST, K_DIM))
        ttnn.deallocate(r)
        ttnn.deallocate(tiles)
        recs.append(rec)
    lane_of_chip = [c % LANES for c in range(n)]
    half = S_rows // 2
    lane_rows = []
    for c in range(n):  # rows [0, half) read lane (c + 1) % 4, [half, S) lane (c + 2) % 4
        w = [2, half, (c + 1) % LANES, S_rows, (c + 2) % LANES]
        lane_rows += w + [0] * (KV_ROWS_WORDS - len(w))

    common = dict(scale=1.0, k_chunk_size=KC, compute_kernel_config=att.ckc, attention_sink=att.sink, max_grid=mg)
    BF16, ROW_BFP4 = ttnn.bringup.SparseKVFormat.BF16, ttnn.bringup.SparseKVFormat.ROW_BFP4
    calls = {
        "win_bf16": lambda: ttnn.bringup.sparse_sdpa(tq, tr, tiw, K_DIM, kv_format=BF16, **common),
        "kvw_bf16": lambda: ttnn.bringup.sparse_sdpa(tq, th, tit, K_DIM, kv_format=BF16, kv_window=tr, **common),
        "row_bfp4": lambda: ttnn.bringup.sparse_sdpa(
            tq, recs[0], tit, K_DIM, kv_format=ROW_BFP4, kv_window=tr, **common
        ),
        "lanes_map": lambda: ttnn.bringup.sparse_sdpa(
            tq,
            recs[0],
            tit,
            K_DIM,
            kv_format=ROW_BFP4,
            kv_window=tr,
            kv_lanes=list(recs),
            kv_lane_of_chip=lane_of_chip,
            kv_lane_map_runtime=True,
            **common,
        ),
        "lanes_rows": lambda: ttnn.bringup.sparse_sdpa(
            tq,
            recs[0],
            tit,
            K_DIM,
            kv_format=ROW_BFP4,
            kv_window=tr,
            kv_lanes=list(recs),
            kv_lane_of_chip=lane_of_chip,
            kv_lane_rows=lane_rows,
            **common,
        ),
    }

    def golden_for(form: str, chip: int):
        if form == "win_bf16":
            return _golden(q, region, None, idx_w, sink)
        if form == "kvw_bf16":
            return _golden(q, region, hists[0], idx_t, sink)
        if form == "row_bfp4":
            return _golden(q, region, rounded[0], idx_t, sink)
        if form == "lanes_map":
            return _golden(q, region, rounded[lane_of_chip[chip]], idx_t, sink)
        a = _golden(q[:, :, :half], region, rounded[(chip + 1) % LANES], idx_t[:, :, :half], sink)
        b = _golden(q[:, :, half:], region, rounded[(chip + 2) % LANES], idx_t[:, :, half:], sink)
        return torch.cat([a, b], 2)

    reps = int(os.environ.get("SDPA_REPS", "8"))
    hashes: dict[str, str] = {}
    host_us: dict[str, float] = {}
    for form in forms:
        call = calls[form]
        seen = None
        for i in range(3):  # the first call and 2 repeats: bit-identical
            out = call()
            chips = [ttnn.to_torch(c).reshape(1, H, S_rows, K_DIM) for c in ttnn.get_device_tensors(out)]
            ttnn.deallocate(out)
            d = _digest(chips)
            assert seen is None or d == seen, f"{form}: repeat {i} differs ({d} vs {seen})"
            seen = d
        hashes[form] = seen
        rels = [_rel(chips[c], golden_for(form, c)) for c in range(n)] if form.startswith("lanes") else None
        if rels is None:  # replicated inputs: one golden, every chip
            gold = golden_for(form, 0)
            rels = [_rel(c, gold) for c in chips]
        worst = max(rels)
        metrics.record(f"sdpa_rel_{form}", round(worst, 6))
        assert worst < SANITY_REL, f"{form}: rel L2 {worst:.4f} vs float64 (sanity bound {SANITY_REL})"
        ttnn.synchronize_device(mesh)
        th_ = []
        outs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            outs.append(call())
            th_.append((time.perf_counter() - t0) * 1e6)
        ttnn.synchronize_device(mesh)
        for o in outs:
            ttnn.deallocate(o)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.deallocate(call())
        ttnn.synchronize_device(mesh)
        dev_ms = (time.perf_counter() - t0) * 1e3 / reps
        host_us[form] = statistics.median(th_)
        metrics.record(f"sdpa_host_us_{form}", round(host_us[form], 1))
        metrics.record(f"sdpa_call_ms_{form}", round(dev_ms, 3))
        print(
            f"SDPA {form}: hash {seen}, rel L2 vs float64 worst chip {worst:.5f} (best {min(rels):.5f}), host "
            f"{host_us[form]:.1f} us a cached call, {dev_ms:.3f} ms a call"
        )
    for t in [tq, tr, th, tiw, tit] + recs:
        ttnn.deallocate(t)

    dump = os.environ.get("SDPA_DUMP", "/tmp/p16b_sdpa.json")
    Path(dump).write_text(json.dumps({"hashes": hashes, "host_us": host_us}, indent=1))
    print(f"SDPA dump: {dump} ({len(hashes)} hashes)")
    base = os.environ.get("SDPA_BASE")
    if base and Path(base).exists():
        old = json.loads(Path(base).read_text())["hashes"]
        bad = [k for k in hashes if k in old and old[k] != hashes[k]]
        missing = [k for k in hashes if k not in old]
        metrics.record("sdpa_hash_mismatch", len(bad))
        print(
            f"SDPA vs {base}: {len(hashes) - len(bad) - len(missing)} same, {len(bad)} differ {bad}, {len(missing)} new"
        )
        assert not bad, f"outputs differ from {base}: {bad}"
