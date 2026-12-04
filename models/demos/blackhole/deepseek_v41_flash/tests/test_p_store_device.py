# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0m / G1 (pone Ph1 ST-1, track store): P's chunk writes into rel7's store on the device (tt/p_store.PagedPStore) against the ZC / host path's bytes.

P = deepseek_v41_flash_d_p TtDS41Model, layers PSTORE_LAYERS (default 0,2,8,14,20: the four KV sources), P's default settings, real weights; the store is
rel7's own objects, standalone: a PagedKVPool (fp8, DSV41_POOL_DTYPE's production dtype) with ring rows PSTORE_RING and the four owners' decode key slabs in
the production layout (column-sharded bfloat8_b k_cache + replicated head slab k_head, DSV41DecodeIndexer.load_keys of zeros). Pages of the other users
are fragmented first (interleaved admits), so the user's page table is not the identity.

  run A  DS41_STORE=slab  (device only): chunks [0, n) -> P's own slabs (the reference: what the ZC / host path reads back)
  run B  DS41_STORE=paged: the same chunks with the store bound to user PSTORE_USER (mesh row user // U), then put_carry of every layer's window at n
  checks (device):
    latents  rel7 pool rows (paged_gather_rows, fp8 -> bf16 exact) of every complete group == host fp8 (zc_emit.bf16_to_fp8_bytes = rel7's kernel
             conversion) of P's slab rows, BIT-EQUAL, on all 8 columns of the user's mesh row; run A == run B slab bytes (P unchanged by the store)
    keys     k_cache (entry e on column e % 8, slot e // 8) / k_head of the user vs (a) the format's host emulation of P's bf16 keys (fp4: rel7's
             _fp4_blocks math; bf16: the keys) PCC >= 0.999 + exact fraction, (b) the ZC path's keys (P's served fp8 rows decoded) PCC (reported;
             gated >= 0.999 under PONE_STORE_KEYS=bf16); every other user / mesh row still zero
    rings    the carried layers' ring rows == host fp8 of P's window carry (slot p % R), other slots zero
PSTORE_MODE=mock: run B only on the simulated Galaxy (every program built and enqueued, no execution): G0m.
Out: PSTORE_OUT/pstore_<id>.json + 'PSTORE_RESULT' log lines.
"""

import json
import os
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

R_, C_ = (int(v) for v in os.environ.get("PSTORE_MESH", "4x8").split("x"))
FAB = os.environ.get("PSTORE_FAB", "1d_ring")
LAYERS = [int(v) for v in os.environ.get("PSTORE_LAYERS", "0,2,8,14,20").split(",")]
CHUNK = int(os.environ.get("PSTORE_CHUNK", "5120"))
NTOK = int(os.environ.get("PSTORE_NTOK", str(2 * CHUNK + CHUNK // 2)))  # (a partial last chunk)
MAXSEQ = int(os.environ.get("PSTORE_MAXSEQ", str(-(-(NTOK + CHUNK) // CHUNK) * CHUNK)))
MODE = os.environ.get("PSTORE_MODE", "device")
OUT = os.environ.get("PSTORE_OUT", "/tmp")
U = int(os.environ.get("PSTORE_U", "2"))
USER = int(os.environ.get("PSTORE_USER", "5"))
RING = int(os.environ.get("PSTORE_RING", "288"))
HEAD_POS = int(
    os.environ.get("PSTORE_HEAD_POS", "4096")
)  # (small: the later chunks skip the head slab, as past 32k in production)
SWITCH = (
    os.environ.get("PONE_STORE_SWITCH_HALO", "0") == "1"
)  # exact user switches: run B's final carries kept in bf16 switch halos
RINGLOAD = (
    os.environ.get("PSTORE_RINGLOAD", "0") == "1"
)  # ST-3: P's carry at h from the rings on device vs load_host + a chunk at h
assert (
    not RINGLOAD or NTOK % 512 == 0
), f"PSTORE_RINGLOAD=1 needs PSTORE_NTOK % 512 == 0 (ST-3 loads P's carry at h = n: h % 32; the chunk at h: h % 512), not {NTOK}"  # (dry run 9bb990f18f3: fail at collection, before the device opens)
CBATCH = (
    os.environ.get("PONE_STORE_CARRY_BATCH", "0") == "1"
)  # run B's final carries: store_api.final_carries + one put_carries
# pone Z1: run B's (and the paged latency reps') P states keep no slot slab (store_api.p_slabs_off: with PSTORE_VIEW + PSTORE_KEYBLOCK);
# run B's own rows for the checks are then the ones P published (recorded at the store's writes), not its slab
SLABS_OFF = os.environ.get("PONE_P_SLABS_OFF", "0") == "1"
# pone Z5 on device: SharedCompressRope (rel7's compressed-layer rows at r j, one strided page copy) == CompressRope (P's own table)
CROPE = os.environ.get("PSTORE_CROPE", "0") == "1"
RTAG = "pstore-runB"  # (run B's request tag: the switch halos it saves load only for a bind with the same tag)
# the 1024 lane (perf-trace 22:35Z, P_SIZES=5120,1024 sharing one store): a second BlockKeyCache of the OTHER grid attached last (so
# the active one until a bind picks), the store's id tables for both sizes, every bind with size=CHUNK; gate: P's run B reads CHUNK's
# cache (the KBLOCK checks) and the other one is never written (needs PSTORE_KEYBLOCK=1; run it with PSTORE_CHUNK=1024)
PERSIZE = os.environ.get("PSTORE_PERSIZE", "0") == "1"
OTHER = 1024 if CHUNK == 5120 else 5120
LBATCH = (
    os.environ.get("PONE_STORE_LOAD_BATCH", "0") == "1"
)  # the ST-3 loads: load_all a set of PSTORE_LOAD_NL layers (default all)
LOAD_NL = int(os.environ.get("PSTORE_LOAD_NL", "0")) or None
RBATCH = os.environ.get("PONE_STORE_REBUILD_BATCH", "0") == "1"
# rebuild lever 1: the rebuild at bind replays captured pieces (warm_rebuild_trace after warm_rebuild_all; needs RBATCH)
RTRACE = os.environ.get("PONE_STORE_REBUILD_TRACE", "0") == "1"
# (the served boot's order, coordinator 12-04 g4e trackgate: warm_rebuild_trace(capture=False) here, store.capture_rebuild_traces() after P's
# runs built their programs (before the timed resume bind); the RINGLOAD arm's bind at h before it rebuilds EAGERLY on the same tables)
RTRACE_LATE = os.environ.get("PSTORE_RTRACE_LATE", "0") == "1"
# one chunk captured as a trace (P.21's ceiling method, tt/perf_trace.py) slab vs paged: does any per-chunk store work survive traces?
TRACED_LAT = (
    os.environ.get("PSTORE_TRACED_LAT", "0") == "1"
)  # the rebuild at bind: KVCache.rebuild_all (sources packed in pieces)
REBUILD = (
    os.environ.get("PSTORE_REBUILD", "0") == "1"
)  # the views rebuilt at bind (needs PSTORE_VIEW=1 PSTORE_KEYBLOCK=1)
KBLOCK = os.environ.get("PSTORE_KEYBLOCK", "0") == "1"  # ST2-P3: run B's indexer reads the store's block-cyclic keys
VIEW = (
    os.environ.get("PSTORE_VIEW", "0") == "1"
)  # pone ST-2: run B reads the history from the store's KV view (HISTORY_SRC=view)
TRACE = (
    os.environ.get("PSTORE_TRACE", "0") == "1"
)  # pone D7 gate: needs TT_METAL_TRACE_ALLOC_TRACKING=1 in the process env
# the final carry's source (tt/store_api.carry_source; the store's default auto: the snapshot where it serves n, else the exact select)
CSRC = os.environ.get("PONE_STORE_CARRY_SRC") or "auto"
ID = f"{'trace-' if TRACE else ''}L{'-'.join(map(str, LAYERS))}-{R_}x{C_}-{CHUNK}-n{NTOK}-{MODE}-{os.environ.get('PONE_STORE_KEYS', 'fp4')}"
ID += {"snapshot": "-csnap", "auto": "-cauto", "select": "-csel"}.get(CSRC, "")
ID += ("-view" if VIEW else "") + ("-kblock" if KBLOCK else "") + (f"-persize{OTHER}" if PERSIZE else "")
PAD_ID = 0xFFFFFFFF


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["fabric_config"] = {
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    }[FAB]
    if os.environ.get("PSTORE_L1_SMALL"):
        p["l1_small_size"] = int(os.environ["PSTORE_L1_SMALL"])
    if TRACE:  # (the stand-in for rel7's traces)
        p["trace_region_size"] = max(int(p.get("trace_region_size", 0) or 0), 16 << 20)
    if (
        os.environ.get("PONE_STORE_REBUILD_TRACE", "0") == "1"
    ):  # (lever 1's captured rebuild pieces; the specs reserve no region)
        p["trace_region_size"] = max(int(p.get("trace_region_size", 0) or 0), 64 << 20)
    if TRACED_LAT:  # (a P chunk's trace: P.21 used 400 MiB a device)
        p["trace_region_size"] = max(
            int(p.get("trace_region_size", 0) or 0), int(os.environ.get("PSTORE_TRACE_REGION", str(400 << 20)))
        )
    return p


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _fp4_ref(x):
    """rel7 DSV41DecodeIndexer._fp4_blocks (e2m1, per-32 power-of-two scale) on the host, fp32."""
    sh = x.shape
    f = x.float().reshape(-1, 32)
    amax = f.abs().amax(dim=-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax, min=6 * 2.0**-126) / 6.0)))
    y = torch.clamp(f / scale, -6.0, 6.0)
    mag = y.abs()
    step = (mag >= 2.0).float() * 0.5 + ((mag >= 4.0).float() * 1.0 + 0.5)
    r = torch.floor(mag / step + 0.5)
    return (r * step * torch.sign(y) * scale).reshape(sh)


def _fp8_of_bf16(x_bf16):
    """host bf16 [n, w] -> the bf16 values of rel7's fp8 e4m3 conversion (zc_emit.bf16_to_fp8_bytes = row_scatter.cpp), exact"""
    from pf_two_node.zc_emit import bf16_to_fp8_bytes

    b = bf16_to_fp8_bytes(x_bf16.contiguous().view(torch.int16).numpy())
    return torch.from_numpy(np.ascontiguousarray(b)).view(torch.float8_e4m3fn).to(torch.bfloat16).reshape(x_bf16.shape)


def _fp8_bytes_host(x_bf16):
    """host bf16 [n, 512] -> rel7's fp8 bytes (uint8 [n, 512])"""
    from pf_two_node.zc_emit import bf16_to_fp8_bytes

    return torch.from_numpy(
        np.ascontiguousarray(bf16_to_fp8_bytes(x_bf16.contiguous().view(torch.int16).numpy()))
    ).reshape(x_bf16.shape)


def _fp8_dev_bytes(md, t, r):
    """an fp8 ROW_MAJOR tensor's bytes on mesh row r (to_torch refuses FP8_E4M3: a raw row copy into uint8 first)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

    n, w = int(t.shape[-2]), int(t.shape[-1])
    u8 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, w]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    ids = ttnn.from_torch(
        torch.arange(n, dtype=torch.int32).reshape(1, n),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    row_copy_raw(u8, t, ids, n)
    h = _dev(u8, r, 0).reshape(-1).to(torch.uint8)
    ttnn.deallocate(u8)
    ttnn.deallocate(ids)
    return h


def _dev(t, r, c):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[r * C_ + c])


class _D:
    """rel7's side, standalone: the paged pool + the key owners' decode key slabs (production layout)"""

    def __init__(self, md, maxseq=None, layers=None, head_pos=None, pages=None, alloc_only=False):
        maxseq, layers = maxseq or MAXSEQ, list(layers or LAYERS)
        head_pos = head_pos or HEAD_POS
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import PagedKVPool

        self.md, self.U = md, U
        pages_user = -(-(maxseq + 128) // 128) if pages is None else int(pages)
        self.pool = PagedKVPool(
            md, U, U * pages_user + 64, max(layers) + 1, maxseq + 128, ring_rows=RING, dtype=ttnn.fp8_e4m3
        )
        B = R_ * U
        # other users first, interleaved: the user's pages are scattered (not 0, 1, 2, ...)
        others = [b for b in range(B) if b // U == USER // U and b != USER]
        for b in others:
            self.pool.admit(b, 300)
        self.pool.admit(USER, 1)
        for b in others:
            self.pool.grow(b, 900)
        self.index_owner = {}
        for L in (2, 8, 14, 20):
            if L not in layers:
                continue
            ratio = 1 if L == 20 else 2
            n_alloc = -(-(maxseq // ratio + 32) // 32) * 32
            n_alloc = -(-n_alloc // (32 * C_)) * (32 * C_)
            nl = n_alloc // C_
            n_head = min(n_alloc, -(-(head_pos // ratio + 32) // 32) * 32)
            if (
                alloc_only
            ):  # (timing only: the slabs' bytes are junk; per chip [B / R, 1, nl, 128] / [B / R, 1, n_head, 128])
                bpr = B // R_
                kc = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([bpr, 1, nl, 128]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
                )
                kh = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([bpr, 1, n_head, 128]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
                )
                self.index_owner[L] = type(
                    "Owner", (), dict(ratio=ratio, cs=True, n_head=n_head, k_cache=kc, k_head=kh)
                )()
                continue
            kc = ttnn.from_torch(
                torch.zeros(B, C_, nl, 128),
                device=md,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(R_, C_)),
            )
            kh = ttnn.from_torch(
                torch.zeros(B, 1, n_head, 128),
                device=md,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(R_, C_)),
            )
            self.index_owner[L] = type("Owner", (), dict(ratio=ratio, cs=True, n_head=n_head, k_cache=kc, k_head=kh))()

    def gather(self, rows, mrow):
        """pool rows (host int64) of mesh row ``mrow`` -> {column: bf16 [n, 512]} (rel7's paged_gather_rows: fp8 -> bf16, exact)"""
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_gather_rows

        ids = ttnn.from_torch(
            rows.to(torch.int32).reshape(1, -1),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        out = paged_gather_rows(self.pool.pool, ids)
        res = {c: _dev(out, mrow, c).reshape(-1, 512).to(torch.bfloat16) for c in range(C_)}
        ttnn.deallocate(out)
        ttnn.deallocate(ids)
        return res


def _chunks():
    return [(lo, min(lo + CHUNK, NTOK)) for lo in range(0, NTOK, CHUNK)]


def _traced_chunk_ms(model, tokens, store, md, monkeypatch, settings, store_api, warm=4, runs=6):
    """PSTORE_TRACED_LAT=1 (coordinator 12-03: does any per-chunk store work survive traces?): chunk [CHUNK, 2 CHUNK) of a fresh
    state per mode (slab, paged with the store bound; chunk 0 eager first), P.21's ceiling method (tt/perf_trace.py): the chunk's
    host inputs once (store tables, ids, begin_chunk, the engram rows kept and cloned inside the layers, layer 0's embedding),
    ``warm`` untraced runs of the layer stack (synced walls), settle runs until weighted_combine sees no new address-keyed
    descriptor, ONE capture, ``runs`` replays (synced walls). The same start every run (the store rewrites the same rows); before
    every untraced run and the capture the window carry [CHUNK - 128, CHUNK) is put back (load_host of the rows chunk 0 left, outside
    the timing: P reads the carry from its ring, which the chunk overwrites); the replays read whatever the ring holds (same work).
    -> {mode: {untraced, traced, reps}}."""
    import statistics

    DRAM = ttnn.DRAM_MEMORY_CONFIG
    lo, hi = CHUNK, min(2 * CHUNK, NTOK)
    assert hi > lo, (NTOK, CHUNK)
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import weighted_combine as WC

        def n_seen():
            return sum(len(wc.seen) for _, wc in WC._STATES.values())

    except Exception:  # (no flat-op descriptor cache to settle)

        def n_seen():
            return 0

    out = {}
    for mode in ("slab", "paged"):
        monkeypatch.setenv("DS41_STORE", mode)
        monkeypatch.setenv("DS41_HISTORY_SRC", "view" if VIEW and mode == "paged" else "slab")
        monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store" if KBLOCK and mode == "paged" else "served")
        settings.refresh()
        st_ = model.new_state(MAXSEQ)
        if mode == "paged":
            store_api.install(store)
            store.bind(USER, None, 0, NTOK)
        for a, e in ((0, CHUNK), (lo, hi)):  # (chunk 0 eager: the prefix; then the timed chunk's host inputs once)
            if mode == "paged":
                store.chunk(a, e, CHUNK)
            ids = torch.full((CHUNK,), PAD_ID, dtype=torch.int64)
            ids[: e - a] = tokens[a:e]
            st_.note_tokens(ids, a, e)
            model.begin_chunk(ids, a)
            if a == 0:
                hh = model.embed(ids, a)
                for i in LAYERS:
                    h2 = model.layer(i, hh, a, st_, end=e)
                    model.free(hh)
                    hh = h2
                model.free(hh)
                if settings.get("TRACE_SAFE") == "on":
                    model.end_chunk(st_)
        carry = {L: st_.window[L]._ring_natural(lo - 128, lo).to(torch.bfloat16) for L in LAYERS}

        def restore():
            for L in LAYERS:
                st_.window[L].load_host(carry[L], lo - 128)
            model.sync()

        wait = getattr(model, "wait_engram", None)
        if wait is not None:
            wait()
        rows = dict(getattr(model, "_engram_dev", None) or {})
        if hasattr(model, "_engram_dev"):
            model._engram_dev.clear()
        # (each run: the chunk's engram rows put back as a clone (device op, inside the capture as in P.21) and P's own
        # take_engram_rows run on them: its TP gather of HOST_HIDE's 1 / TP shares (g1_traced1: a bare clone handed the layer
        # 20 of 160 rows) and the chunk's history / index-key prefetches (their starts put back before every run))
        pf0 = (getattr(model, "_pf_start", None), getattr(model, "_kpf_start", None))
        prev_take = vars(model).get("take_engram_rows")
        orig_take = prev_take if prev_take is not None else type(model).take_engram_rows

        def take(layer):
            model._engram_dev[layer] = ttnn.clone(rows[layer], memory_config=DRAM)
            return orig_take(layer) if prev_take is not None else orig_take(model, layer)

        model.take_engram_rows = take
        inp = model.embed(ids, lo)

        def fwd():
            memo = getattr(st_, "memo", None)
            if memo is not None:
                memo.clear()
            if hasattr(model, "_pf_start"):
                model._pf_start, model._kpf_start = pf0
            x = inp
            for i in LAYERS:
                x2 = model.layer(i, x, lo, st_, end=hi)
                if x is not inp:
                    model.free(x)
                x = x2
            return x

        walls = []
        for _k in range(warm):
            restore()
            t = time.perf_counter()
            o = fwd()
            model.sync()
            walls.append(1e3 * (time.perf_counter() - t))
            model.free(o)
        settle, quiet = 0, 0
        while quiet < 2 and settle < 20:
            before = n_seen()
            restore()
            model.free(fwd())
            settle += 1
            quiet = quiet + 1 if n_seen() == before else 0
        restore()
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        try:
            tout = fwd()
        finally:
            ttnn.end_trace_capture(md, tid, cq_id=0)
        model.sync()
        tw = []
        for k in range(2 + runs):
            t = time.perf_counter()
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            model.sync()
            if k >= 2:
                tw.append(1e3 * (time.perf_counter() - t))
        ttnn.release_trace(md, tid)
        model.free(tout)
        model.free(inp)
        if prev_take is None:
            del model.take_engram_rows
        else:
            model.take_engram_rows = prev_take
        for t in rows.values():
            if t.is_allocated():
                ttnn.deallocate(t)
        st_.free()
        if mode == "paged":
            store.finish()
            store_api.install(None)
        out[mode] = dict(
            untraced=round(statistics.median(walls[1:] or walls), 2),
            traced=round(statistics.median(tw), 2),
            settle=settle,
            reps=dict(untraced=[round(x, 2) for x in walls], traced=[round(x, 2) for x in tw]),
        )
    return out


def _run(model, tokens, state, store=None, guard=None, replay=None, outs=None):
    """P's chunks [0, NTOK) through LAYERS (the adapter's per-chunk sequence: begin_chunk, embed, layers with the chunk's end,
    TRACE_SAFE's end_chunk). ``guard`` (pone D7): tracked ids checked after each chunk; ``replay``: rel7's stand-in trace
    replayed between chunks (as rel7's decode runs between P's chunks)."""
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    for lo, hi in _chunks():
        if guard is not None:
            guard.begin()
        if store is not None:
            store.chunk(lo, hi, CHUNK)
        ids = torch.full((CHUNK,), PAD_ID, dtype=torch.int64)
        ids[: hi - lo] = tokens[lo:hi]
        state.note_tokens(ids, lo, hi)
        model.begin_chunk(ids, lo)
        h = model.embed(ids, lo)
        for i in LAYERS:
            h2 = model.layer(i, h, lo, state, end=hi)
            model.free(h)
            h = h2
        if outs is not None:  # (the last layer's output, two chips' rows: run A vs run B, HISTORY_SRC=view)
            ht = getattr(h, "streams", h)  # (P's block boundary DevH: its mHC streams; else the tensor itself)
            # (only rows of positions < hi: a partial last chunk's later rows are pad, their outputs undefined (they read view /
            # key rows past n); a chip's rows: its mesh row's W = CHUNK / R_ positions from lo + q W, q = the chip's mesh row)
            # (P's rows per chip m = x.shape[-2] in chip-linear position order: chip k = r TP + c holds positions lo + k m ..)
            keep = []
            for k in (0, R_ * C_ - 1):
                x = ttnn.to_torch(ttnn.get_device_tensors(ht)[k]).float()
                m = int(x.shape[-2])
                nv = max(0, min(m, hi - (lo + k * m)))
                keep.append(x[..., :nv, :])
            outs.append(keep)
        model.free(h)
        if settings.get("TRACE_SAFE") == "on":
            model.end_chunk(state)
        if guard is not None:
            guard.check(f"chunk [{lo}, {hi})")
        if replay is not None:
            replay()
    model.sync()


def _crope_rows_equal(model, md, monkeypatch, settings):
    """pone Z5 on device: for every compression ratio, P's CompressRope (its own table) and SharedCompressRope over rel7's compressed-
    layer table (built here as rel7 builds it: the checkpoint's precompute_freqs_cis, rope_tables, bf16 [P, 64] replicated) give the
    same tiled rows a chip for several chunk starts (bit-equal), POS_DYNAMIC on. -> {ratio: {equal, starts}}"""
    from models.demos.blackhole.deepseek_v41_flash.reference import ref_layer as RL
    from models.demos.blackhole.deepseek_v41_flash.tt.attention import rope_tables
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import CompressRope, SharedCompressRope
    from models.demos.deepseek_v41_flash_d_p.tt.kv import rope_freqs

    monkeypatch.setenv("DS41_POS_DYNAMIC", "on")
    settings.refresh()
    ck = os.environ.get("BRINGUP_HF", "/mnt/tt-data/ssinghal/deepseek-v41-flash-1017")
    old = (RL.CKPT_DIR, RL._model_module)
    RL.CKPT_DIR, RL._model_module = ck, None
    try:
        mod, args = RL.load_model_module(), RL.model_args()
        npos = MAXSEQ + 64
        fc = mod.precompute_freqs_cis(
            args.rope_head_dim,
            npos,
            args.original_seq_len,
            args.compress_rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
        )
    finally:
        RL.CKPT_DIR, RL._model_module = old
    c, s = rope_tables(fc)
    rep_ = ttnn.ReplicateTensorToMesh(md)
    ext = {
        k: ttnn.from_torch(
            v.to(torch.bfloat16).contiguous(),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep_,
        )
        for k, v in (("cos", c), ("sin", s))
    }
    cfg = model.cfg
    out = {}
    for r in sorted({cfg.ratio(i) for i in range(cfg.n_layers) if cfg.ratio(i)}):
        probe = next(i for i in range(cfg.n_layers) if cfg.ratio(i) == r)
        own = CompressRope(md, rope_freqs(cfg, probe), MAXSEQ, r)
        shr = SharedCompressRope(md, ext, MAXSEQ, r)
        n = CHUNK // r
        starts = [g0 for g0 in (0, n, 2 * n, own.rows_max - n) if 0 <= g0 and g0 + n <= own.rows_max]
        eq = True
        for g0 in starts:
            a, b = own._rows(g0, n), shr._rows(g0, n)
            for x, y in zip(a, b):
                for k in (0, R_ * C_ - 1):
                    eq &= bool(
                        torch.equal(
                            _dev(x, k // C_, k % C_).view(torch.int16), _dev(y, k // C_, k % C_).view(torch.int16)
                        )
                    )
                ttnn.deallocate(x)
                ttnn.deallocate(y)
        out[str(r)] = dict(equal=bool(eq), starts=starts)
        for t in (own.cos, own.sin):
            ttnn.deallocate(t)
    for t in ext.values():
        ttnn.deallocate(t)
    return out


def _dram_mib(md):
    """DRAM allocated a bank (MiB, synced), or None where the runtime has no memory view (the dry run)"""
    try:
        from pf_two_node.p7_memprobe import dram

        return dram(md)["alloc_mib"]
    except Exception:
        return None


def _dram_delta(a, b):
    return None if a is None or b is None else round(b - a, 2)


def _slab_bytes(state):
    out = {}
    for L in (2, 8, 14, 20):
        if L in state.compress:
            cc = state.compress[L]
            out[L] = (
                cc.ckv.to_host(NTOK),
                cc.index_k.served_bytes(NTOK) if cc.index_k.fp8 else cc.index_k.to_host(NTOK),
            )
    return out


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R_, C_), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(7200)
def test_p_store(mesh_device, device_params, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if (
        MODE == "mock" and RTRACE
    ):  # (the simulated Galaxy cannot capture a trace: lever 1's pieces run eagerly on their tables)
        monkeypatch.setenv("PONE_STORE_REBUILD_CAPTURE", "0")

    os.makedirs(OUT, exist_ok=True)
    res = dict(id=ID, layers=LAYERS, chunk=CHUNK, ntok=NTOK, maxseq=MAXSEQ, user=USER, U=U, ring=RING, mode=MODE)
    t0 = time.time()
    from models.demos.deepseek_v41_flash_d_p.tt.experts import expert_cache_dir
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import bringup_spec

    # (the routed experts' laid-out cache of the spec's art path, as PInProc's adapter loads them: a cold build is ~3 min a layer)
    model = TtDS41Model(
        mesh_device, model_path(), LAYERS, max_seq=MAXSEQ, chunk=CHUNK, weight_cache=expert_cache_dir(bringup_spec())
    )
    logger.info(
        f"PSTORE {ID}: P loaded in {time.time() - t0:.1f} s; settings STORE default {settings.table['STORE'].default}"
    )
    d = _D(mesh_device)
    store = PS.PagedPStore(
        d, chunk_sizes=(CHUNK, OTHER) if PERSIZE else (CHUNK,)
    )  # (persistent id tables: before any capture)
    if PERSIZE:  # (every bind of this test is run B's size: as the backend's bind(size=) of the request's lane)
        assert KBLOCK, "PSTORE_PERSIZE=1 needs PSTORE_KEYBLOCK=1"
        _bind0 = store.bind
        store.bind = lambda *a, **k: _bind0(*a, **dict(k, size=CHUNK))
    if CBATCH:  # (PONE_STORE_CARRY_BATCH: carry_all + its id tables, before warm builds their programs)
        store.attach_carry_batch(LAYERS)
        res["carry_all_mib_per_chip"] = round(len(LAYERS) * 128 * 1024 / 2**20, 3)
    store.warm()  # (every write program built with SKIP ids, nothing written: before any capture)
    g = torch.Generator().manual_seed(4321)
    tokens = torch.randint(100, 120000, (NTOK,), generator=g, dtype=torch.int64)
    outs_a0 = None
    if (
        REBUILD and MODE != "mock"
    ):  # (coordinator 12-03: a run A BEFORE the rebuild warm-up's gathers: CCL state vs the views)
        monkeypatch.setenv("DS41_STORE", "slab")
        settings.refresh()
        sa0 = model.new_state(MAXSEQ)
        outs_a0 = []
        _run(model, tokens, sa0, outs=outs_a0)
        sa0.free()
    kvcache = None
    if VIEW:  # (the replicated KV view, D1 (a): persistent + warmed before any capture)
        from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PVK

        kvcache = PVK.KVCache(store)
        kvcache.warm()
        if (
            REBUILD or RINGLOAD
        ):  # (a bind at h > 0 rebuilds the views (the RINGLOAD arm binds at h): its gathers + programs first)
            from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl1
            from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS as SP1

            kvcache.set_broadcast(lambda t: pccl1.all_gather(t, 2, SP1))
            kvcache.warm_rebuild()
            if RBATCH:
                kvcache.warm_rebuild_all()
            if RTRACE:
                kvcache.set_broadcast_out(lambda t, out: pccl1.all_gather(t, 2, SP1, out=out))
                kvcache.warm_rebuild_trace(capture=not RTRACE_LATE)
    kblock = None
    if (
        KBLOCK and d.index_owner
    ):  # (ST2-P3: P's grid = the model's chunk, its max_seq; persistent + warmed before any capture)
        from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PVB

        kblock = PVB.BlockKeyCache(store, CHUNK, MAXSEQ)
        kblock.warm()
        if REBUILD or RINGLOAD:  # (a bind at h > 0 rebuilds the views: the chunk at h of the RINGLOAD arm binds at h)
            from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl2
            from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS as SP2
            from models.demos.deepseek_v41_flash_d_p.tt.common import TP_AXIS as TP2

            kblock.set_gathers(lambda t: pccl2.all_gather(t, 2, TP2), lambda t: pccl2.all_gather(t, 2, SP2))
            kblock.warm_rebuild()
            if RBATCH:
                kblock.warm_rebuild_all()
            if RTRACE:
                kblock.set_gathers_out(
                    lambda t, out: pccl2.all_gather(t, 2, TP2, out=out),
                    lambda t, out: pccl2.all_gather(t, 2, SP2, out=out),
                )
                kblock.warm_rebuild_trace(capture=not RTRACE_LATE)
    kb_other = None
    if PERSIZE and kblock is not None:  # (the other lane's cache: built, warmed as the backend does, attached last)
        kb_other = PVB.BlockKeyCache(store, OTHER, MAXSEQ, sizes=(OTHER,))
        kb_other.warm()
        if REBUILD or RINGLOAD:
            kb_other.set_gathers(lambda t: pccl2.all_gather(t, 2, TP2), lambda t: pccl2.all_gather(t, 2, SP2))
            kb_other.warm_rebuild()
            if RBATCH:
                kb_other.warm_rebuild_all()
            if RTRACE:
                kb_other.set_gathers_out(
                    lambda t, out: pccl2.all_gather(t, 2, TP2, out=out),
                    lambda t, out: pccl2.all_gather(t, 2, SP2, out=out),
                )
                kb_other.warm_rebuild_trace(capture=not RTRACE_LATE)
    if RTRACE and kvcache is not None and kblock is not None:
        res["rebuild_trace_mib_per_chip"] = dict(
            kv=round(kvcache.trace_bytes_per_chip() / 2**20, 2),
            keys=round(kblock.trace_bytes_per_chip() / 2**20, 2),
        )
    kcache = None
    if os.environ.get("PONE_KEYVIEW", "cache") == "cache" and d.index_owner:
        # (the key view cache, F-S10: its buffers and every program (appends per chunk size, the load per user) before any capture)
        from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV0
        from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl0
        from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS as SP0
        from models.demos.deepseek_v41_flash_d_p.tt.common import TP_AXIS as TP0

        kcache = PV0.KeyCache(store, lambda t, dim, axis: pccl0.all_gather(t, dim, TP0 if axis == 1 else SP0))
        kcache.warm()
    mrow, u = USER // U, USER % U
    ref = None
    if MODE != "mock":  # ---- run A: P's own slabs only
        monkeypatch.setenv("DS41_STORE", "slab")
        settings.refresh()  # (P's load froze the settings: HOST_GLUE snapshot)
        m0 = _dram_mib(mesh_device)
        sa = model.new_state(MAXSEQ)
        res.setdefault("state_alloc_mib_per_bank", {})["slab"] = _dram_delta(m0, _dram_mib(mesh_device))
        outs_a = []
        _run(model, tokens, sa, outs=outs_a)
        if (
            outs_a0 is not None
        ):  # (run A after the rebuild warm-up vs run A before it: the same slab path, bit-equal unless CCL state broke)
            p0 = [
                float(torch.corrcoef(torch.stack([x.reshape(-1), y.reshape(-1)]))[0, 1])
                for a, bb in zip(outs_a0, outs_a)
                for x, y in zip(a, bb)
                if x.numel()
            ]
            res["run_a_after_warm_vs_before"] = dict(
                bit_equal=all(torch.equal(x, y) for a, bb in zip(outs_a0, outs_a) for x, y in zip(a, bb)),
                pcc_min=round(min(p0), 6),
                per_chunk_chip=[round(x, 6) for x in p0],
            )
            logger.info(f"PSTORE {ID}: run A after the rebuild warm-up vs before: {res['run_a_after_warm_vs_before']}")
        ref = _slab_bytes(sa)
        sa.free()
    # ---- run B: the store
    monkeypatch.setenv("DS41_STORE", "paged")
    settings.refresh()
    assert store_api.mode() == "paged", store_api.mode()
    keys_bf16, lat_bf16, orig_lat = {}, {}, None
    if MODE != "mock":
        orig = store.write_keys

        def write_keys(layer, keys_dev, lo, hi):
            r = PS.SRC_RATIO[layer]
            keys_bf16[(layer, lo)] = _dev(keys_dev, 0, 0).reshape(-1, 128)[: hi // r - lo // r].float()
            return orig(layer, keys_dev, lo, hi)

        if SLABS_OFF:  # (Z1: run B's latents as P published them: the checks' reference in place of its slab)
            orig_lat = store.write_latents

            def write_latents(layer, rows_dev, lo, hi):
                r = PS.SRC_RATIO[layer]
                lat_bf16[(layer, lo)] = _dev(rows_dev, 0, 0).reshape(-1, 512)[: hi // r - lo // r].to(torch.bfloat16)
                return orig_lat(layer, rows_dev, lo, hi)

            store.write_latents = write_latents

        store.write_keys = write_keys
    prev = store_api.install(store)
    store.attach_key_cache(kcache)  # (run B's key writes append to the view)
    store.attach_kv_cache(kvcache)  # (run B's latent writes append to the KV view; HISTORY_SRC=view reads it)
    store.attach_key_block(
        kblock
    )  # (run B's key writes place rel7's keys in P's block layout; INDEX_K_SOURCE=store reads it)
    other_pre = None
    if kb_other is not None:
        store.attach_key_block(kb_other)
        res["persize"] = dict(grids=sorted(store.key_blocks), active_after_attach=int(store.key_block.S))
        if MODE != "mock":  # (the other grid's cache as it is now (warm wrote nothing): compared at the end)
            other_pre = {L: _dev(kb_other.view(L), mrow, 0).nan_to_num() for L in kb_other.buf}
    shalo = None
    if SWITCH:  # (one slot a user: U x rows users, every layer P computes; persistent + warmed before any capture)
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import SwitchHalos

        shalo = SwitchHalos(store, layers=LAYERS, users=U * R_)
        rep = ttnn.ReplicateTensorToMesh(mesh_device)
        z128 = ttnn.from_torch(
            torch.zeros(1, 1, 128, 512),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        z192 = ttnn.from_torch(
            torch.zeros(1, 1, 192, 512),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        shalo.warm(z128, z192)
        ttnn.deallocate(z128)
        ttnn.deallocate(z192)
        store.attach_switch_halos(shalo)
        if CBATCH:
            shalo.warm_batch(store.carry_all)
        res["switch_halo_mib_per_chip"] = round(shalo.bytes_per_chip() / 2**20, 3)
    if KBLOCK:
        monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store")
        settings.refresh()
    if VIEW:
        monkeypatch.setenv("DS41_HISTORY_SRC", "view")
        settings.refresh()
    if TRACE:  # (TRACE_SAFE at the state's build: its window caches allocate their persistent carry buffers then)
        monkeypatch.setenv("DS41_TRACE_SAFE", "on")
        settings.refresh()
    m0 = _dram_mib(mesh_device)
    sb = model.new_state(MAXSEQ)  # (P's slot state exists before rel7's captures, as the engine caches do)
    res.setdefault("state_alloc_mib_per_bank", {})["paged"] = _dram_delta(m0, _dram_mib(mesh_device))
    if SLABS_OFF:
        offs = [getattr(c.ckv, "off", False) and getattr(c.index_k, "off", False) for c in sb.compress.values()]
        res["slabs_off_caches"] = f"{sum(offs)}/{len(offs)}"
        assert offs and all(offs), (
            "PONE_P_SLABS_OFF: run B's caches kept their slabs (needs PSTORE_VIEW + PSTORE_KEYBLOCK)",
            offs,
        )
    guard = replay = keep_alive = None
    if TRACE:  # ---- pone D7 gate: a stand-in for rel7's traces, captured after everything persistent exists
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import TraceGuard

        # (the final carry's programs built before the capture: the snapshot's page copy (into the store's own buffer) and the
        # select (ring gather + embedding, its output freed))
        if CSRC in ("snapshot", "auto"):
            store_api.snapshot_carry(sb.window[LAYERS[0]], 0, store.carry_buf, warm=True)
        if CSRC in ("select", "auto"):
            ttnn.deallocate(store_api.select_carry(sb.window[LAYERS[0]], 0, store, warm=True))
        if CBATCH:  # (final_carries' page copies into carry_all: the snapshot's, the select output's)
            from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy as _pc

            if CSRC in ("snapshot", "auto"):
                store_api.snapshot_carry(sb.window[LAYERS[0]], 0, store.carry_all, warm=True)
            if CSRC in ("select", "auto"):
                _x = store_api.select_carry(sb.window[LAYERS[0]], 0, store, warm=True)
                _pc(_x, store.carry_all, 0, 0, 128)
                ttnn.deallocate(_x)
        x_in = ttnn.from_torch(
            torch.ones(1, 1, 32, 32), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        )
        y_w = ttnn.multiply(
            ttnn.add(x_in, x_in), 0.5
        )  # (warm the stand-in's programs: no program build inside a capture)
        ttnn.deallocate(y_w)
        model.sync()
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        keep_alive = [ttnn.multiply(ttnn.add(x_in, x_in), 0.5)]  # (the captured stand-in's output stays allocated)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        guard = TraceGuard(mesh_device, [tid], strict=False)  # (every leak listed: the gate fails at the end)
        n_replays, replay_errors = [0], []

        def _replay():
            try:  # (the tracker's execute_trace wrapper raises on a live unsafe buffer: recorded, the run goes on)
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
                n_replays[0] += 1
            except RuntimeError as e:
                replay_errors.append(str(e)[:2000])
                with open(os.path.join(OUT, f"pstore_replay_refused_{len(replay_errors)}.txt"), "w") as fh:
                    fh.write(
                        str(e)
                    )  # (TRACEBACKS=1: allocation stacks + the tracker's Python referrer analysis, in full)
                logger.info(f"PSTORE {ID}: replay refused (full message follows)\n{e}")

        replay = _replay

    store.bind(USER, None, 0, NTOK, tag=RTAG)  # (run B = one request: its switch halos saved under RTAG)
    # (coordinator 12-03: pad positions (>= n) must never reach the store. Before run B: the user's pool rows of entries >= n
    # (every source, up to the user's pages' end) and its key-slab entries >= n, as they are now; compared after run B)
    pad_pre = {}
    if MODE != "mock":
        pool_pre = _fp8_dev_bytes(mesh_device, d.pool.pool, mrow).reshape(-1, 512)
        cap_tok = int(store._pages.numel()) * PS.PAGE_TOKENS
        for L in (2, 8, 14, 20):
            if L not in LAYERS and L not in d.index_owner:
                continue
            r = PS.SRC_RATIO[L]
            e = torch.arange(NTOK // r, cap_tok // r)
            pad_pre[("pool", L)] = (e, pool_pre[d.pool.phys_rows(USER, L, e)].clone())
        for L, ix in d.index_owner.items():
            pad_pre[("keys", L)] = {c: _dev(ix.k_cache, mrow, c).float().clone() for c in range(C_)}
    t1 = time.time()
    outs_b = []
    _run(model, tokens, sb, store=store, guard=guard, replay=replay, outs=outs_b)
    if (
        MODE != "mock"
    ):  # (P's last-layer output, run B vs run A: bit-equal with the slab history; HISTORY_SRC=view: PCC, D2's fp8)
        pa = []
        for a, bb in zip(outs_a, outs_b):
            for x, y in zip(a, bb):
                if x.numel() == 0:  # (a chip whose rows are all pad in a partial last chunk)
                    continue
                pa.append(float(torch.corrcoef(torch.stack([x.reshape(-1), y.reshape(-1)]))[0, 1]))
        res["p_out_b_vs_a"] = dict(
            pcc_min=round(min(pa), 6),
            bit_equal=all(torch.equal(x, y) for a, bb in zip(outs_a, outs_b) for x, y in zip(a, bb)),
        )
        res["p_out_pcc_per_chunk_chip"] = [
            round(x, 6) for x in pa
        ]  # (chunk-major: chunk0 chip0, chunk0 last chip, chunk1 ..)
        res["p_out_a_absmax"] = [round(float(x.abs().max()), 4) for a in outs_a for x in a if x.numel()]
        res["p_out_b_absmax"] = [round(float(y.abs().max()), 4) for bb in outs_b for y in bb if y.numel()]
    carries = {}
    cdiag = (
        []
    )  # (trace mode: the carry(cap) leak of g1_t2, per layer: which path, what stays alive, which dealloc left its tensor)
    spy_log = []
    if guard is not None:
        from models.demos.deepseek_v41_flash_d_p.tt import attention as _att
        from models.demos.deepseek_v41_flash_d_p.tt import ccl as _ccl

        _orig_dealloc = _att.dealloc

        def _spy(t):
            was = t.is_allocated()
            addr = t.buffer_address() if was else None
            _orig_dealloc(t)
            spy_log.append((addr, was, t.is_allocated(), id(t) in _ccl._KEEP, addr in _ccl._PINNED))

        monkeypatch.setattr(_att, "dealloc", _spy)
        guard.begin()
    t_carry = 0.0  # (host: the final carries' calls only, not the reference reads)
    if CBATCH:  # (one final_carries: every layer's rows into carry_all, one put_carries)
        _t = time.perf_counter()
        corders = store_api.final_carries(sb.window, LAYERS, NTOK, store, CSRC)
        t_carry += time.perf_counter() - _t
        if MODE != "mock":
            allx = _dev(store.carry_all, 0, 0).reshape(-1, 512).to(torch.bfloat16)
            for k, L in enumerate(LAYERS):
                x = allx[k * 128 : (k + 1) * 128]
                if corders[L] == "snapshot":
                    x = x[torch.arange(NTOK - 128, NTOK) % 128]
                carries[L] = x
        res["carry_orders"] = {str(L): o for L, o in corders.items()}
    for L in [] if CBATCH else LAYERS:
        wc = sb.window[L]
        if guard is not None:
            tail = getattr(wc, "_tail", None)
            d0, n0 = guard.snapshot(), len(spy_log)
            path = dict(
                L=L,
                keep=wc.keep,
                ring=wc.ring is not None,
                tail0=None if tail is None else tail[0],
                tail_keep=tail is not None and tail[1] is wc._keep_buf,
                pending=getattr(wc, "_pending", None) is not None,
            )
        _t = time.perf_counter()
        c, corder, cowned = store_api.final_carry(wc, NTOK, store, CSRC)
        t_carry += time.perf_counter() - _t
        if guard is not None:
            d1 = guard.snapshot()
            path["alive_after_carry"] = sorted(set(d1[tid]) - set(d0[tid]))
            path["c_addr"] = c.buffer_address() if c.is_allocated() else None
        if MODE != "mock":
            x = _dev(c, 0, 0).reshape(128, 512).to(torch.bfloat16)
            if corder == "snapshot":  # (natural order: row i = position NTOK - 128 + i, at snapshot row p % 128)
                x = x[torch.arange(NTOK - 128, NTOK) % 128]
            carries[L] = x
        _t = time.perf_counter()
        store.put_carry(L, c, NTOK, order=corder)
        if cowned and c is not wc.tables.zero_carry and c.is_allocated():
            ttnn.deallocate(c)
        t_carry += time.perf_counter() - _t
        if guard is not None:
            import gc

            gc.collect()
            d2 = guard.snapshot()
            path["alive_after_free"] = sorted(set(d2[tid]) - set(d0[tid]))
            path["c_freed"] = not c.is_allocated()
            path["deallocs"] = len(spy_log) - n0
            path["dealloc_kept"] = [
                x for x in spy_log[n0:] if x[1] and x[2]
            ]  # (addr, was, still allocated, in _KEEP, in _PINNED)
            cdiag.append(path)
            logger.info(f"PSTORE {ID}: carry diag {path}")
    res["carry_host_ms"] = round(1e3 * t_carry, 2)
    if guard is not None:
        res["carry_diag"] = cdiag
        res["pinned"] = sorted(_ccl._PINNED)
        guard.check("carries")
        replay()
        model.sync()
        res["trace"] = dict(
            tracker_checks=guard.checks,
            leaks=sum(len(x[2]) for x in guard.leaks),
            leak_detail=[(lab, {str(k): v[:2500] for k, v in ids.items()}) for lab, _t, ids in guard.leaks][:20],
            replays=n_replays[0],
            replay_errors=replay_errors[:3],
            trace_safe="on",
        )
        logger.info(f"PSTORE {ID}: trace guard {res['trace']}")
        # (hypothesis of g1_t3: a buffer a program build leaves (its binary), not a tensor, is what stays tracked when a program
        # is first built after the capture. Probe, after the last replay and outside the gate: a never-built op twice)
        probe = {}
        for rep in ("first", "second"):
            guard.begin()
            xp = ttnn.from_torch(
                torch.ones(1, 1, 64, 96), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            )
            yp = ttnn.exp(xp)
            ttnn.deallocate(yp)
            ttnn.deallocate(xp)
            found = guard.check(f"probe {rep}: ttnn.exp of a new shape after the capture, outputs freed")
            probe[rep] = {str(k): v[:300] for _l, _t, ids in found for k, v in ids.items()}
        res["probe_new_program"] = probe
        logger.info(f"PSTORE {ID}: probe {probe}")
    model.sync()
    ok_carry_src = True
    if (
        MODE != "mock"
    ):  # (the final carries == the ring's rows [n - 128, n) read on the host from their owner chips, any n)
        eq = {}
        for L in LAYERS:
            want = sb.window[L]._ring_natural(NTOK - 128, NTOK).to(torch.bfloat16)
            eq[L] = bool(torch.equal(carries[L][max(0, 128 - NTOK) :], want[max(0, 128 - NTOK) :]))
        res["carry_eq_ring_host"] = eq
        ok_carry_src = all(eq.values())
        if NTOK % 64 == 0 and CSRC in ("snapshot", "auto"):  # (aligned: also == the ring path's; after the last replay)
            eq2 = {}
            for L in LAYERS:
                c = sb.window[L].carry(NTOK)
                eq2[L] = bool(torch.equal(_dev(c, 0, 0).reshape(128, 512).to(torch.bfloat16), carries[L]))
                if c is not sb.window[L].tables.zero_carry and c.is_allocated():
                    ttnn.deallocate(c)
            res["carry_snapshot_eq_ring"] = eq2
            ok_carry_src &= all(eq2.values())
    res["run_b_s"] = round(time.time() - t1, 2)
    res["stand_in_outputs_alive"] = keep_alive is not None and all(t.is_allocated() for t in keep_alive)
    if (
        pad_pre
    ):  # (after run B: pool rows of entries >= n untouched; key-slab entries >= n: which changed (by design KC-1's static
        # ids write a chunk's whole tiles, zeros past its complete groups; exact ids only the partial tile))
        pool_post = _fp8_dev_bytes(mesh_device, d.pool.pool, mrow).reshape(-1, 512)
        padr = {}
        for (kind, L), v in pad_pre.items():
            if kind == "pool":
                e, before = v
                after = pool_post[d.pool.phys_rows(USER, L, e)]
                padr[f"pool{L}_rows_ge_n_untouched"] = bool(torch.equal(after, before))
                padr[f"pool{L}_rows_ge_n_changed"] = int((after != before).any(dim=1).sum())
        for L, ix in d.index_owner.items():
            r = int(ix.ratio)
            En = NTOK // r
            ch, maxe = 0, -1
            for c in range(C_):
                a, b = _dev(ix.k_cache, mrow, c).float()[u, 0], pad_pre[("keys", L)][c][u, 0]
                slots = torch.arange(a.shape[0])
                ent = slots * C_ + c  # (cs: entry e on column e % C_ at slot e // C_)
                m = ent >= En
                diff = (a != b).any(dim=1) & m
                ch += int(diff.sum())
                if bool(diff.any()):
                    maxe = max(maxe, int(ent[diff].max()))
            padr[f"keys{L}_entries_ge_n_changed"] = ch
            padr[f"keys{L}_last_changed_entry"] = maxe
            padr[f"keys{L}_n_entries"] = En
        res["pad_writes"] = padr
        logger.info(f"PSTORE {ID}: pad writes (positions >= n): {padr}")
    res["store"] = store.finish()
    store_api.install(prev)
    ok_ring_all = True
    if RINGLOAD and MODE != "mock":
        # (ST-3 [coordinator 12-03]: after run B's final carries (rings = fp8 of positions [n - 128, n)), two fresh P states at h = n:
        # reference = load_host of the host fp8 values of those rows; device = load_ring_device through the store's RingCarryLoader.
        # The ring rows of [h - 128, h) and the bookkeeping must be equal, then one chunk [h, h + CHUNK) from each state (the same
        # tokens, the slot history seeded) must give bit-equal outputs on the rows < its end)
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import RingCarryLoader
        from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl3
        from models.demos.deepseek_v41_flash_d_p.tt import resume
        from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS as SP3

        h = NTOK
        ld = RingCarryLoader(store, lambda t, out: pccl3.all_gather(t, 2, SP3, out=out))
        store.attach_ring_loader(ld)
        if LBATCH:  # (the batched loads' buffers: the loader's and the switch halos', before their programs are built)
            store.attach_load_batch(LOAD_NL or len(LAYERS))
            res["load_batch_mib_per_chip"] = round(ld.batch_bytes_per_chip() / 2**20, 3)
        prev_ring = store_api.install(store)  # (the chunk at h publishes to the store)
        # (a RESUME bind at h, as serving does: a fresh bind at 0 would drop the user's switch halos (12-03 review fix); it rebuilds
        # the attached views, their gathers set above)
        store.bind(USER, None, h, NTOK, tag=RTAG)
        eager_ld = int(
            store.stats.get("rebuild_eager_pieces", 0)
        )  # (RTRACE_LATE: this bind's pieces ran eagerly, before the captures)
        ld.warm(sb.window[LAYERS[0]].ring.t)
        if LBATCH:
            store.warm_load_batch(sb.window[LAYERS[0]].ring.t)
        sr, sdv = model.new_state(MAXSEQ), model.new_state(MAXSEQ)
        rl = {}
        t_ld = time.perf_counter()
        if LBATCH:  # (load_window_carry's batched form: P's bookkeeping a layer, the device writes as load_all sets)
            pairs = []
            for L in LAYERS:
                sdv.window[L].load_ring_device(h, lambda rt, L=L: pairs.append((L, rt)))
            ld.load_all(pairs, h)
        else:
            for L in LAYERS:
                sdv.window[L].load_ring_device(h, lambda rt, L=L: ld.load(L, h, rt))
        model.sync()
        res["ring_load_ms"] = round(1e3 * (time.perf_counter() - t_ld), 2)
        if LBATCH:  # (both ways on one scratch state, PSTORE_REPS reps: host enqueue and synced)
            stm = model.new_state(MAXSEQ)
            lt = {}
            for _rep_i in range(max(3, int(os.environ.get("PSTORE_REPS", "3")))):
                for how in ("per_layer", "batch"):
                    model.sync()
                    t = time.perf_counter()
                    if how == "batch":
                        ld.load_all([(L, stm.window[L].ring.t) for L in LAYERS], h)
                    else:
                        for L in LAYERS:
                            ld.load(L, h, stm.window[L].ring.t)
                    th = time.perf_counter()
                    model.sync()
                    lt.setdefault(how, []).append((1e3 * (th - t), 1e3 * (time.perf_counter() - t)))
            stm.free()
            res["ring_load_timing_ms"] = {
                how: dict(
                    host=round(sorted(x[0] for x in v)[len(v) // 2], 2),
                    synced=round(sorted(x[1] for x in v)[len(v) // 2], 2),
                    reps=[(round(a, 2), round(b, 2)) for a, b in v],
                )
                for how, v in lt.items()
            }
            logger.info(
                f"PSTORE {ID}: ring loads ({len(LAYERS)} layers) per layer vs batch {res['ring_load_timing_ms']}"
            )
        for L in LAYERS:
            sr.window[L].load_host(_fp8_of_bf16(carries[L]).to(torch.bfloat16), h - 128)
            a, bb = sr.window[L].ring.host_rows(), sdv.window[L].ring.host_rows()
            rows = torch.tensor([p % 192 for p in range(h - 128, h)])
            same_rows = all(bool(torch.equal(a[k][rows], bb[k][rows])) for k in (0, R_ * C_ - 1))
            ra, rd = sr.window[L].ring, sdv.window[L].ring
            same_book = (ra.pos, ra.vend, ra.own) == (rd.pos, rd.vend, rd.own) and sdv.window[L].carry_ready(h)
            rl[L] = dict(rows=same_rows, bookkeeping=bool(same_book))
            if (
                not same_rows
            ):  # (diagnosis: the device rows vs the host decode of the ring's actual bytes, exact and subnormal-flushed)
                ra_rows = a[0][rows].float()
                rd_rows = bb[0][rows].float()
                Rr = int(store.pool.ring_rows)
                attns = getattr(store.d, "attns", None)
                slot = int(attns[int(L)].ring_slot) if attns is not None else int(L)
                base = int(store.pool.ring_base(slot)) + (USER % store.U) * Rr
                pool8 = _fp8_dev_bytes(mesh_device, d.pool.pool, mrow).reshape(-1, 512)
                byt = pool8[torch.tensor([base + p % Rr for p in range(h - 128, h)])]
                exact = byt.view(torch.float8_e4m3fn).to(torch.float32)
                sub = ((byt & 0x78) == 0) & ((byt & 0x07) != 0)
                flush = exact.clone()
                flush[sub] = 0.0
                rl[L]["diag"] = dict(
                    rows_differ=int((ra_rows != rd_rows).any(dim=1).sum()),
                    max_abs=float((ra_rows - rd_rows).abs().max()),
                    dev_eq_exact_decode=bool(torch.equal(rd_rows, exact)),
                    dev_eq_flush_decode=bool(torch.equal(rd_rows, flush)),
                    host_ref_eq_exact_decode=bool(torch.equal(ra_rows, exact)),
                    subnormal_codes=int(sub.sum()),
                )
        # (the exact arm, coordinator 12-03: the bf16 rows themselves (an APC hit's restored halo records) -> load_rows, vs load_host of
        # the same bf16 rows: no fp8 anywhere; a third state)
        sx, sxr = model.new_state(MAXSEQ), model.new_state(MAXSEQ)
        ex = {}
        for L in LAYERS:
            rows_t = ttnn.from_torch(
                carries[L].reshape(1, 1, 128, 512),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            sx.window[L].load_ring_device(h, lambda rt, L=L, rows_t=rows_t: ld.load_rows(rows_t, h, rt))
            model.sync()
            ttnn.deallocate(rows_t)
            sxr.window[L].load_host(carries[L].to(torch.bfloat16), h - 128)
            a, bb = sxr.window[L].ring.host_rows(), sx.window[L].ring.host_rows()
            rows = torch.tensor([p % 192 for p in range(h - 128, h)])
            ex[L] = all(bool(torch.equal(a[k][rows], bb[k][rows])) for k in (0, R_ * C_ - 1))
        res["ring_load_exact_rows"] = {str(k): v for k, v in ex.items()}
        ok_contig = True
        if LBATCH and ld.nl is not None and ld.nl >= len(LAYERS):
            # (apc's carry_restored batched, coordinator 12-04: every layer's bf16 rows in ONE tensor (store_api.ContiguousRows, layers
            # in reverse order) -> one mesh gather + one copy_multi for all layers == load_rows a layer (sx), exactly)
            from models.demos.deepseek_v41_flash_d_p.tt import store_api as SA

            order = list(reversed(LAYERS))
            big = torch.zeros(ld.nl * 128, 512)
            for j, L in enumerate(order):
                big[j * 128 : (j + 1) * 128] = carries[L].reshape(128, 512).float()
            rows_c = ttnn.from_torch(
                big.reshape(1, 1, -1, 512),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            sxc = model.new_state(MAXSEQ)
            SA.load_window_carry(sxc.window, LAYERS, h, store, rows=SA.ContiguousRows(rows_c, order))
            model.sync()
            ttnn.deallocate(rows_c)
            rows = torch.tensor([p % 192 for p in range(h - 128, h)])
            exc = {}
            for L in LAYERS:
                a, bb = sx.window[L].ring.host_rows(), sxc.window[L].ring.host_rows()
                exc[L] = all(bool(torch.equal(a[k][rows], bb[k][rows])) for k in (0, R_ * C_ - 1))
            res["ring_load_contiguous_rows"] = {str(k): v for k, v in exc.items()}
            ok_contig = all(exc.values())
        if (
            shalo is not None
        ):  # (a switch away (run B's final carries saved) and back: P's ring rows == run B's own (cold) ring rows)
            sw = model.new_state(MAXSEQ)
            swr, swr_diag = {}, {}
            if LBATCH:  # (the switch halos' batched load: one copy_multi a set)
                sw_pairs = []
                for L in LAYERS:
                    sw.window[L].load_ring_device(h, lambda rt, L=L: sw_pairs.append((L, rt)))
                shalo.load_all(USER, sw_pairs, h, RTAG)
                model.sync()
            for L in LAYERS:
                if not LBATCH:
                    sw.window[L].load_ring_device(h, lambda rt, L=L: shalo.load(USER, L, h, rt, RTAG))
                    model.sync()
                a, bb = sb.window[L].ring.host_rows(), sw.window[L].ring.host_rows()
                rows = torch.tensor([p % 192 for p in range(h - 128, h)])
                # (cold reference OWNER-aware: a ring block one chip owns (P's write_own) is valid only on that chip, so the cold
                # rows are _ring_natural's (each block from its owner's copy), not chip 0's / the last chip's raw rows)
                cold_nat = sb.window[L]._ring_natural(h - 128, h).to(torch.bfloat16)
                swr[L] = all(bool(torch.equal(bb[k][rows].to(torch.bfloat16), cold_nat)) for k in (0, R_ * C_ - 1))
                if not swr[
                    L
                ]:  # (diagnosis: the saved slot vs the carry rows, the loaded rows vs the carry, cold vs the carry)
                    nat = carries[L].float()
                    sl = ttnn.to_torch(ttnn.get_device_tensors(shalo.buf)[0]).float().reshape(-1, 512)
                    base = shalo._base(USER, L)
                    slot_rows = sl[base : base + 128]
                    loaded = bb[0][rows].float()
                    cold = a[0][rows].float()
                    swr_diag[L] = dict(
                        slot_eq_carry=bool(torch.equal(slot_rows, nat)),
                        slot_rows_differ=int((slot_rows != nat).any(dim=1).sum()),
                        loaded_eq_carry=bool(torch.equal(loaded, nat)),
                        loaded_eq_slot=bool(torch.equal(loaded, slot_rows)),
                        cold_eq_carry=bool(torch.equal(cold, nat)),
                        cold_rows_differ_from_carry=int((cold != nat).any(dim=1).sum()),
                    )
            res["switch_back_eq_cold"] = {str(k): v for k, v in swr.items()}
            res["switch_diag"] = {str(k): v for k, v in swr_diag.items()}
            ex.update({f"switch{k}": v for k, v in swr.items()})
            sw.free()
        sx.free()
        sxr.free()
        store.finish()
        res["ring_load"] = {str(k): v for k, v in rl.items()}
        ok_ring = all(v["rows"] and v["bookkeeping"] for v in rl.values()) and all(ex.values()) and ok_contig
        # one chunk at h from each state (the store bound at h: its views rebuilt; the same writes twice)
        ext = torch.randint(100, 120000, (CHUNK,), generator=torch.Generator().manual_seed(77), dtype=torch.int64)
        full = torch.cat([tokens, ext])
        outs_h = {}
        for name, stt in (("host", sr), ("device", sdv)):
            resume.seed_history(stt, full, h)
            store.bind(USER, None, h, h + CHUNK, tag=RTAG)
            store.chunk(h, h + CHUNK, CHUNK)
            ids = torch.full((CHUNK,), PAD_ID, dtype=torch.int64)
            ids[:CHUNK] = ext
            stt.note_tokens(ids, h, h + CHUNK)
            model.state = (
                stt  # (dry run 9bb990f18f3: begin_chunk reads the ACTIVE state (adapter.py sets it before each chunk))
            )
            model.begin_chunk(ids, h)
            hh = model.embed(ids, h)
            for i in LAYERS:
                h2 = model.layer(i, hh, h, stt, end=h + CHUNK)
                model.free(hh)
                hh = h2
            ht = getattr(hh, "streams", hh)
            outs_h[name] = [ttnn.to_torch(ttnn.get_device_tensors(ht)[k]).float() for k in (0, R_ * C_ - 1)]
            model.free(hh)
            if settings.get("TRACE_SAFE") == "on":
                model.end_chunk(stt)
            model.sync()
            sfin = store.finish()  # (incl. the bind at h's host time: pages, page table, the views' rebuild)
            res.setdefault("bind_at_h_host_ms", {})[name] = {
                k: v for k, v in sfin.items() if k.startswith("host_ms_bind")
            }
        res["chunk_at_h_bit_equal"] = all(torch.equal(x, y) for x, y in zip(outs_h["host"], outs_h["device"]))
        ok_ring &= res["chunk_at_h_bit_equal"]
        res[
            "carry_format"
        ] = "rings fp8 (rel7 pool dtype): the restored carry is fp8(bf16 rows); cold P's carry is the bf16 rows"
        ok_ring_all = ok_ring
        logger.info(
            f"PSTORE {ID}: ST-3 ring load {rl}, chunk at h bit-equal {res['chunk_at_h_bit_equal']}, {res['ring_load_ms']} ms"
        )
        sr.free()
        sdv.free()
        store.attach_ring_loader(None)
        ld.free()
        store_api.install(prev_ring)
    srcs = [L for L in (2, 8, 14, 20) if L in LAYERS]
    nch = len(_chunks())
    assert res["store"]["latent_writes"] == len(srcs) * nch and res["store"]["key_writes"] == len(srcs) * nch, res[
        "store"
    ]
    logger.info(f"PSTORE {ID}: run B done ({res['run_b_s']} s), store {res['store']}")
    if kb_other is not None:  # (run B's bind(size=CHUNK) made CHUNK's cache the active one: its writes, key_block_view)
        res["persize"]["active_after_run_b"] = int(store.key_block.S)
        assert store.key_block is kblock, res["persize"]
    if MODE == "mock":
        logger.info(f"PSTORE_RESULT {ID}: BUILD_OK (mock: every program of P + the store built and enqueued)")
        json.dump(res, open(os.path.join(OUT, f"pstore_{ID}.json"), "w"), indent=1)
        return
    if SLABS_OFF:  # (Z1: no slab in run B's state; P's published rows, natural order, no served index rows)
        if orig_lat is not None:
            store.write_latents = orig_lat
        got = {
            L: (torch.cat([lat_bf16[(L, lo)] for lo, _ in _chunks() if (L, lo) in lat_bf16]), None)
            for L in (2, 8, 14, 20)
            if any((L, lo) in lat_bf16 for lo, _ in _chunks())
        }
    else:
        got = _slab_bytes(sb)
    ok = True
    if "pad_writes" in res:  # (the pool rows of positions >= n untouched: a pad write would be read by a later resume)
        ok &= all(v for k, v in res["pad_writes"].items() if k.endswith("_untouched"))
    # ---- P unchanged by the store (run A == run B, P's own served bytes)
    res["p_slab_equal"] = {
        L: bool(torch.equal(ref[L][0], got[L][0]) and got[L][1] is not None and torch.equal(ref[L][1], got[L][1]))
        for L in ref
    }
    if not (
        VIEW or KBLOCK
    ):  # (the view / store keys change P's numerics on purpose (D2 / D3): its later slabs differ; PCC below)
        ok &= all(res["p_slab_equal"].values())
    # ---- latents: pool == host fp8 of P's slab rows, bit-equal, every column of the user's mesh row
    lat = {}
    for L in sorted(ref):
        r = PS.SRC_RATIO[L]
        e = torch.arange(NTOK // r)
        rows = d.pool.phys_rows(USER, L, e)
        want = _fp8_of_bf16(got[L][0][: e.numel()].to(torch.bfloat16))
        cols = d.gather(rows, mrow)
        eq = [bool(torch.equal(cols[c].view(torch.int16), want.view(torch.int16))) for c in range(C_)]
        nbad = int((cols[0].view(torch.int16) != want.view(torch.int16)).sum())
        lat[L] = dict(entries=int(e.numel()), bit_equal_cols=sum(eq), mismatched_values_col0=nbad)
        ok &= all(eq)
    res["latents"] = lat
    # ---- keys
    fmt = os.environ.get("PONE_STORE_KEYS", "fp4")
    keys, devs = {}, {}
    for L, ix in d.index_owner.items():
        r = ix.ratio
        E = NTOK // r
        nat = torch.cat([keys_bf16[(L, lo)] for lo, _ in _chunks()])[:E]
        emu = _fp4_ref(nat) if fmt == "fp4" else nat
        zc = got[L][1]  # served fp8 rows (uint8 [.., 192]; None under Z1: P serves none)
        from models.demos.deepseek_v41_flash_d_p.tt.compressor import fp8_rows_decode

        zcv = fp8_rows_decode(zc)[:E].float() if zc is not None else None
        kc = {c: _dev(ix.k_cache, mrow, c).float() for c in range(C_)}  # [U, 1, nl, 128]
        dev = torch.zeros(E, 128)
        for c in range(C_):
            nc = -(-(E - c) // C_)
            dev[c::C_] = kc[c][u, 0, :nc]
        kh = _dev(ix.k_head, mrow, 0).float()
        m = min(E, ix.n_head)
        head_eq = bool(torch.equal(kh[u, 0, :m], dev[:m]))
        others_zero = all(bool((kc[c][[x for x in range(U) if x != u]] == 0).all()) for c in range(C_))
        other_rows_zero = all(bool((_dev(ix.k_cache, rr, 0).float() == 0).all()) for rr in range(R_) if rr != mrow)
        devs[L] = dev
        keys[L] = dict(
            entries=E,
            pcc_vs_format=round(_pcc(dev, emu), 6),
            exact_frac_vs_format=round(float((dev == emu).float().mean()), 6),
            max_abs_vs_format=float((dev - emu).abs().max()),
            pcc_vs_zc=round(_pcc(dev, zcv), 6) if zcv is not None else None,
            pcc_format_vs_zc=round(_pcc(emu, zcv), 6) if zcv is not None else None,
            head_entries=m,
            head_equals_slab=head_eq,
            other_users_zero=others_zero,
            other_rows_zero=other_rows_zero,
        )
        ok &= keys[L]["pcc_vs_format"] >= 0.999 and head_eq and others_zero and other_rows_zero
        if fmt == "bf16":
            ok &= keys[L]["pcc_vs_zc"] >= 0.999
    res["keys"] = keys
    if (
        kblock is not None
    ):  # (ST2-P3: the block cache == rel7's slab keys (the fp4 emulation exactly) at P's served-key places)
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import block_rows

        kbchk = {}
        for L, ix in d.index_owner.items():
            r = int(ix.ratio)
            E = NTOK // r
            q, row = block_rows(torch.arange(E), CHUNK, R_, r)
            good = True
            for qq in range(R_):
                got_b = _dev(kblock.view(L), qq, C_ - 1).float().reshape(-1, 128)
                m = q == qq
                good &= bool(torch.equal(got_b[row[m]], devs[L][m]))
            kbchk[L] = good
        res["key_block_equal_slab"] = kbchk
        res["key_block_crows"] = {L: int(v) for L, v in kblock.crows.items()}
        ok &= all(kbchk.values())
    # ---- rings
    rings = {}
    for L, x in carries.items():
        base = d.pool.ring_base(L) + u * RING
        cols = d.gather(torch.arange(base, base + RING), mrow)
        want = torch.zeros(RING, 512, dtype=torch.bfloat16)
        for i, p in enumerate(range(NTOK - 128, NTOK)):
            if p >= 0:
                want[p % RING] = x[i]
        want = _fp8_of_bf16(want)
        eq = sum(bool(torch.equal(cols[c].view(torch.int16), want.view(torch.int16))) for c in range(C_))
        rings[L] = eq
        ok &= eq == C_
    res["rings_bit_equal_cols"] = rings
    # ---- ST-2 views (tt/p_views.py, common to every D1 option): KVView raw fp8 rows == the pool's bytes of the user's entries
    # (host fp8 of P's rows), KeyView == the keys read from the slabs above (natural order); on the user's mesh row
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

    store.bind(USER, None, 0, NTOK)  # (the views read the bound user's pages)
    kvv = PV.KVView(store, max_rows={1: MAXSEQ, 2: MAXSEQ // 2}, step=1024)
    kyv = PV.KeyView(
        store,
        lambda t, dim, axis: pccl.all_gather(t, dim, TP_AXIS if axis == 1 else SP_AXIS),
        max_entries=MAXSEQ,
        step=2048,
    )
    views = {}
    for L in sorted(ref):
        r = PS.SRC_RATIO[L]
        E = NTOK // r
        out, nb = kvv.build(L, E)
        want8 = _fp8_bytes_host(got[L][0][:E].to(torch.bfloat16))
        got8 = _fp8_dev_bytes(mesh_device, out, mrow)[: E * 512].reshape(E, 512)
        v = dict(kv_rows=E, kv_bit_equal=bool(torch.equal(got8, want8)))
        if L in d.index_owner:
            ix = d.index_owner[L]
            kc = {c: _dev(ix.k_cache, mrow, c).float() for c in range(C_)}
            nat = torch.zeros(E, 128)
            for c in range(C_):
                nc = -(-(E - c) // C_)
                nat[c::C_] = kc[c][u, 0, :nc]
            for nn in (E, min(E, int(ix.n_head) - 32)):
                kt = kyv.build(L, nn)
                v[f"key_view_{nn}_equal"] = bool(torch.equal(_dev(kt, mrow, 0).float().reshape(-1, 128)[:nn], nat[:nn]))
                ttnn.deallocate(kt)
            if (
                kcache is not None
            ):  # (the appended view, then the view rebuilt from the slab: both == the slab's keys, natural order)
                for tag in ("key_cache_equal", "key_cache_load_equal"):
                    if tag == "key_cache_load_equal":
                        kcache.load(L)
                    v[tag] = all(
                        bool(torch.equal(_dev(kcache.view(L), mrow, c).float().reshape(-1, 128)[:E], nat[:E]))
                        for c in (0, C_ - 1)
                    )
        views[L] = v
        ok &= all(x for k, x in v.items() if k != "kv_rows")
    store.finish()
    kvv.free()
    kyv.free()
    res["views"] = views
    if REBUILD and kvcache is not None and kblock is not None and MODE != "mock":
        # (D1 (a) rebuild at bind: overwrite every view with a constant, bind at h (the store rebuilds them from the pool / the key
        # slabs), then the rebuilt rows == rel7's bytes (host fp8 of P's rows) / rel7's keys at P's places, on the first and last
        # mesh rows; the rebuild's latency)
        h = (NTOK // 2) // 1024 * 1024
        store.bind(USER, None, 0, NTOK)
        for L in sorted(kvcache.buf):
            r = PS.SRC_RATIO[L]
            n = CHUNK // r
            junk = ttnn.from_torch(
                torch.full((1, 1, n, 512), 3.0),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            for e0 in range(0, kvcache.E[L] - n + 1, n):
                kvcache.prepare(e0 * r, e0 * r + CHUNK, CHUNK)  # (pone wire pb2: append reads a table the chunk's prepare made)
                kvcache.append(L, junk, e0)
            ttnn.deallocate(junk)
        for L in sorted(kblock.buf):
            r = int(d.index_owner[L].ratio)
            n = CHUNK // r
            jt = ttnn.typecast(
                ttnn.from_torch(
                    torch.full((1, 1, n, 128), 3.0),
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                ),
                ttnn.bfloat8_b,
            )
            for lo in range(0, NTOK, CHUNK):
                kblock.prepare(lo, lo + CHUNK, CHUNK)  # (pone wire pb2: as above)
                kblock.append(L, jt, lo // r, n)
            ttnn.deallocate(jt)
        store.finish()
        model.sync()
        if (
            RTRACE and RTRACE_LATE
        ):  # (the late captures: after P's programs; the bind at h above ran the pieces eagerly)
            n_cap = store.capture_rebuild_traces()
            model.sync()
            res["rebuild_trace_late"] = dict(
                captures=n_cap, eager_pieces_before=eager_ld, again=store.capture_rebuild_traces()
            )
            res["rebuild_trace_mib_per_chip"] = dict(
                kv=round(kvcache.trace_bytes_per_chip() / 2**20, 2),
                keys=round(kblock.trace_bytes_per_chip() / 2**20, 2),
            )
            logger.info(f"PSTORE {ID}: late rebuild captures {res['rebuild_trace_late']}")
        t_rb = time.perf_counter()
        store.bind(USER, None, h, NTOK)  # (the resume: rebuild_views)
        model.sync()
        res["rebuild_ms"] = round(1e3 * (time.perf_counter() - t_rb), 2)
        rb = {}
        for L in sorted(kvcache.buf):
            r = PS.SRC_RATIO[L]
            E = h // r
            want8 = _fp8_bytes_host(got[L][0][:E].to(torch.bfloat16))
            rb[f"kv{L}"] = all(
                bool(torch.equal(_fp8_dev_bytes(mesh_device, kvcache.view(L), rr)[: E * 512].reshape(E, 512), want8))
                for rr in (0, R_ - 1)
            )
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import block_rows

        for L in sorted(kblock.buf):
            r = int(d.index_owner[L].ratio)
            E = h // r
            q, row = block_rows(torch.arange(E), CHUNK, R_, r)
            good = True
            for qq in range(R_):
                gb = _dev(kblock.view(L), qq, 0).float().reshape(-1, 128)
                m = q == qq
                good &= bool(torch.equal(gb[row[m]], devs[L][:E][m]))
            rb[f"keys{L}"] = good
        if (
            RBATCH
        ):  # (the KV views both ways, the keys alone: host enqueue and synced, PSTORE_REPS reps; the store still bound at h)
            rt_ = {}
            for _rep_i in range(max(3, int(os.environ.get("PSTORE_REPS", "3")))):
                for how in ("kv_per_source", "kv_batch", "keys_per_owner", "keys_batch"):
                    model.sync()
                    t = time.perf_counter()
                    if how == "kv_batch":
                        kvcache.rebuild_all(h)
                    elif how == "kv_per_source":
                        for L in sorted(kvcache.buf):
                            kvcache.rebuild(L, h)
                    elif how == "keys_batch":
                        kblock.rebuild_all(h)
                    else:
                        for L in sorted(kblock.buf):
                            kblock.rebuild(L, h)
                    th = time.perf_counter()
                    model.sync()
                    rt_.setdefault(how, []).append((1e3 * (th - t), 1e3 * (time.perf_counter() - t)))
            res["rebuild_timing_ms"] = {
                how: dict(
                    host=round(sorted(x[0] for x in v)[len(v) // 2], 2),
                    synced=round(sorted(x[1] for x in v)[len(v) // 2], 2),
                    reps=[(round(a, 2), round(b, 2)) for a, b in v],
                )
                for how, v in rt_.items()
            }
            logger.info(f"PSTORE {ID}: rebuild at h={h} timing {res['rebuild_timing_ms']}")
        sfin = store.finish()
        res["rebuild_stats"] = {
            k: v for k, v in sfin.items() if k.startswith("host_ms_") and "rebuild" in k or k.endswith("_pieces")
        }
        res["rebuild_equal"] = rb
        ok &= all(rb.values())
        logger.info(f"PSTORE {ID}: rebuild at h={h}: {rb}, {res['rebuild_ms']} ms")
    sb.free()
    # ---- latency (user rule 2026-12-03): PSTORE_REPS (>= 3) reps of each mode, PIPELINED (no per-chunk sync, one sync at the end of the
    # request), wall ms a chunk = request wall / chunks; a fresh state each rep, the store re-bound (no key capture: the timed path)
    store.write_keys = orig
    store.attach_key_cache(None)  # (latency rows comparable with the runs before the key view cache)
    reps = max(3, int(os.environ.get("PSTORE_REPS", "3")))
    lat_ms = {"slab": [], "paged": []}
    cb_ms = {}  # (CBATCH: the final carries per layer vs batched, host + synced, per rep)
    for _ in range(reps):
        for mode in ("slab", "paged"):
            monkeypatch.setenv("DS41_STORE", mode)
            # (PSTORE_VIEW: the paged reps read the history from the KV view (its appends stay attached), the slab reps as before)
            monkeypatch.setenv("DS41_HISTORY_SRC", "view" if VIEW and mode == "paged" else "slab")
            monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store" if KBLOCK and mode == "paged" else "served")
            settings.refresh()
            st_ = model.new_state(MAXSEQ)
            if mode == "paged":
                store_api.install(store)
                store.bind(USER, None, 0, NTOK)
            model.sync()
            t = time.perf_counter()
            _run(model, tokens, st_, store=store if mode == "paged" else None)  # (ends with model.sync())
            lat_ms[mode].append(1e3 * (time.perf_counter() - t) / len(_chunks()))
            if mode == "paged" and CBATCH:  # (the final carries both ways on this state: host enqueue, then synced)
                for how in ("per_layer", "batch"):
                    t = time.perf_counter()
                    if how == "batch":
                        store_api.final_carries(st_.window, LAYERS, NTOK, store, CSRC)
                    else:
                        for L in LAYERS:
                            c, corder, cowned = store_api.final_carry(st_.window[L], NTOK, store, CSRC)
                            store.put_carry(L, c, NTOK, order=corder)
                            if cowned:
                                store_api.free_carry_rows(st_.window[L], c)
                    th = time.perf_counter()
                    model.sync()
                    cb_ms.setdefault(how, []).append((1e3 * (th - t), 1e3 * (time.perf_counter() - t)))
            if mode == "paged":
                store.finish()
                store_api.install(None)
            st_.free()
    med = {k: round(sorted(v)[len(v) // 2], 2) for k, v in lat_ms.items()}
    if cb_ms:
        res["carry_batch_timing_ms"] = {
            how: dict(
                host=round(sorted(x[0] for x in v)[len(v) // 2], 2),
                synced=round(sorted(x[1] for x in v)[len(v) // 2], 2),
                reps=[(round(a, 2), round(b, 2)) for a, b in v],
            )
            for how, v in cb_ms.items()
        }
        logger.info(
            f"PSTORE {ID}: final carries ({len(LAYERS)} layers) per layer vs batch {res['carry_batch_timing_ms']}"
        )
    res["latency_ms_per_chunk_pipelined"] = dict(
        median=med, reps={k: [round(x, 2) for x in v] for k, v in lat_ms.items()}
    )
    res["store_overhead_pct"] = round(100.0 * (med["paged"] - med["slab"]) / med["slab"], 2)
    if CROPE and MODE != "mock":
        res["crope_rows_equal"] = _crope_rows_equal(model, mesh_device, monkeypatch, settings)
        ok &= all(v["equal"] for v in res["crope_rows_equal"].values())
        logger.info(f"PSTORE {ID}: Z5 compressed rope rows, rel7's vs P's own: {res['crope_rows_equal']}")
    if TRACED_LAT and MODE != "mock":
        try:  # (a measurement: its failure is recorded with every other result, the run is then not ok)
            tl = _traced_chunk_ms(model, tokens, store, mesh_device, monkeypatch, settings, store_api)
            res["traced_chunk_ms"] = tl
            ts = tl["slab"]["traced"]
            res["traced_store_overhead_pct"] = round(100.0 * (tl["paged"]["traced"] - ts) / ts, 2) if ts > 0 else None
            logger.info(
                f"PSTORE {ID}: one chunk traced (P.21 method) {tl}, store overhead {res['traced_store_overhead_pct']}%"
            )
        except Exception as e:
            import traceback

            res["traced_chunk_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            logger.info(f"PSTORE {ID}: traced chunk failed: {traceback.format_exc()[-3000:]}")
            ok = False
            if store.binding is not None:
                store.finish()
            store_api.install(None)
    ok &= ok_carry_src and ok_ring_all
    if (
        VIEW or KBLOCK
    ) and "p_out_b_vs_a" in res:  # (D2's fp8 history vs P's bfp4 records: no gross issue; the benchmark is the bar)
        ok &= res["p_out_b_vs_a"]["pcc_min"] >= float(os.environ.get("PSTORE_VIEW_PCC", "0.95"))
    if TRACE:
        ok &= res["trace"]["leaks"] == 0 and not res["trace"]["replay_errors"]
    if other_pre is not None:  # (the other grid's cache: no write in the whole test (every bind is CHUNK's))
        res["persize"]["other_untouched"] = all(
            torch.equal(_dev(kb_other.view(L), mrow, 0).nan_to_num(), v) for L, v in other_pre.items()
        )
        ok &= res["persize"]["other_untouched"]
    res["ok"] = bool(ok)
    json.dump(res, open(os.path.join(OUT, f"pstore_{ID}.json"), "w"), indent=1, default=str)
    logger.info(f"PSTORE_RESULT {ID}: ok={ok} {json.dumps(res, default=str)}")
    if kcache is not None:
        kcache.free()
    if kvcache is not None:
        store.attach_kv_cache(None)
        kvcache.free()
    if kblock is not None:
        store.attach_key_block(None)
        kblock.free()
    if kb_other is not None:
        kb_other.free()
    if shalo is not None:
        store.attach_switch_halos(None)
        shalo.free()
    store.free()
    assert ok, res


# ==================================================================================================== G1b: per-chunk cost in the in-process driver
TUSER = int(os.environ.get("PSTORE_TUSER", "7"))
TMAXSEQ = int(os.environ.get("PSTORE_TMAXSEQ", "1044480"))
IDS_DIR = os.environ.get("P7_IDS_DIR", "/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/p7demo/prompts/ids")
GEOM = os.environ.get("P7_GEOM", "/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/p7demo/prompts/geometry_b8.json")


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((R_, C_), _params(), id=f"time-{R_}x{C_}")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(7200)
def test_p_store_time(mesh_device, device_params, monkeypatch):
    """PInProc (P7_P_LAYERS, default 21 under DS41_DECODER_SKIP=decode) on prompt u<PSTORE_TUSER> at cap = floor512(n - 2560), one boot:
    'store' = prefill_store (DS41_STORE=paged: the store's writes, no export, no per-chunk sync, ids from the request), 'noexp' = today's driver
    with P7_P_NOEXPORT=1 + ids from the request (audit-p H1 'both' = 73.1 ms/chunk [M]): the difference is the store's per-chunk cost.
    The rel7 side is standalone (pool + production-layout key slabs at TMAXSEQ, one user); P7_P_PASSES-like order store, noexp, store.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings
    from pf_two_node.p7_inproc import PInProc

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_IDS_CALLER", "1")
    os.makedirs(OUT, exist_ok=True)
    ids = np.load(os.path.join(IDS_DIR, f"u{TUSER}.npy")).astype(np.int64)
    cap = max((ids.size - 2560) // 512 * 512, 512)
    geom = json.load(open(GEOM))
    P = PInProc(mesh_device, nslot=1, max_seq=TMAXSEQ)
    settings.refresh()
    d = _D(mesh_device, maxseq=TMAXSEQ, layers=list(range(P.n_layers)), head_pos=32768, pages=-(-(cap + 256) // 128))
    store = PS.PagedPStore(d, chunk_sizes=(P.chunk,))
    store.warm()
    res = dict(user=TUSER, n=int(ids.size), cap=cap, chunk=P.chunk, layers=P.n_layers, passes={})
    warm = min(cap, 3 * P.chunk)
    t = P.prefill_store(7399, ids[: warm + 1], warm, store, user=USER)
    logger.info(f"PSTORE_TIME warm-up {t}")
    # (user rule 2026-12-03: median of >= 3 reps; pipelined = no per-chunk sync (compute_s / chunks, one sync after the chunks), synced =
    #  P7_P_CHUNK_TIMES=1 (a sync after every chunk: the chunk's device time alone, median over the chunks of a rep))
    reps = max(3, int(os.environ.get("PSTORE_REPS", "3")))
    boot_ts = os.environ.get("DS41_TRACE_SAFE", "off")
    res["trace_safe_boot"] = boot_ts
    # store = the defaults (PONE_STORE_KEY_IDS=static, PONE_STORE_EMB_TILE=1, 64 scatter cores); store_max = scatter on the whole grid;
    # store_old = the key path before (exact key ids uploaded a chunk, RM embedding + to_layout), same boot
    order = [
        (n, r_)
        for r_ in range(reps)
        for n in (
            "store",
            "noexp",
            "store_max",
            "store_old",
            "store_ts",
            "store_nokeys",
            "store_nolat",
            "store_cast",
            "store_lut",
        )
    ]
    order += [(n, r_) for r_ in range(reps) for n in ("store_synced", "noexp_synced")]
    for name0, rep in order:
        name = f"{name0}#{rep}"
        synced = name0.endswith("_synced")
        if synced:
            monkeypatch.setenv("P7_P_CHUNK_TIMES", "1")
        else:
            monkeypatch.delenv("P7_P_CHUNK_TIMES", raising=False)
        monkeypatch.setenv("PONE_STORE_SCATTER_CORES", "max" if name0 == "store_max" else "64")
        monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh" if name0 == "store_old" else "static")
        monkeypatch.setenv("PONE_STORE_EMB_TILE", "0" if name0 == "store_old" else "1")
        # (TRACE_SAFE: the boot's value (DS41_TRACE_SAFE at the state build, its keep buffers allocated then); store_ts flips it)
        flip = {"on": "off", "off": "on"}[boot_ts]
        monkeypatch.setenv(
            "PONE_STORE_SKIP", {"store_nokeys": "keys", "store_nolat": "latents"}.get(name0, "")
        )  # (timing split)
        monkeypatch.setenv(
            "PONE_STORE_LAT_CAST", os.environ.get("PSTORE_CAST", "rm") if name0 == "store_cast" else "off"
        )
        monkeypatch.setenv(
            "PONE_STORE_LAT_KERNEL", "lut" if name0 == "store_lut" else os.environ.get("PSTORE_LAT_KERNEL", "stock")
        )
        monkeypatch.setenv("DS41_TRACE_SAFE", flip if name0 == "store_ts" else boot_ts)
        settings.refresh()
        if name0.startswith("noexp"):
            monkeypatch.setenv("DS41_STORE", "slab")
            monkeypatch.setenv("P7_P_NOEXPORT", "1")
            settings.refresh()
            tm = P.prefill(7400, ids[: cap + 1], cap, lambda fr: None, geom, slot=0)
            monkeypatch.setenv("DS41_STORE", "paged")
            monkeypatch.delenv("P7_P_NOEXPORT")
            settings.refresh()
        else:
            try:
                tm = P.prefill_store(7400, ids[: cap + 1], cap, store, user=USER)
            except Exception as e:  # noqa: BLE001 - (store_cast: a cast the op refuses is a result)
                if name0 != "store_cast":
                    raise
                res.setdefault("errors", {})[name] = f"{type(e).__name__}: {str(e)[:300]}"
                logger.info(f"PSTORE_TIME {name}: FAILED {res['errors'][name]}")
                continue
        if synced:
            cm = sorted(tm["chunk_ms"])
            tm["ms_per_chunk"] = round(cm[len(cm) // 2], 2)  # (median chunk, synced)
        else:
            tm["ms_per_chunk"] = round(1e3 * tm["compute_s"] / tm["chunks"], 2)
        res["passes"][name] = tm
        logger.info(f"PSTORE_TIME {name}: {tm}")
    meds = {}
    for name0 in (
        "store",
        "noexp",
        "store_max",
        "store_old",
        "store_ts",
        "store_nokeys",
        "store_nolat",
        "store_cast",
        "store_lut",
        "store_synced",
        "noexp_synced",
    ):
        got_ = [
            res["passes"][f"{name0}#{r_}"]["ms_per_chunk"] for r_ in range(reps) if f"{name0}#{r_}" in res["passes"]
        ]
        if not got_:
            continue
        v = sorted(got_)
        meds[name0] = dict(median=v[len(v) // 2], reps=v)
    res["median_ms_per_chunk"] = meds
    json.dump(res, open(os.path.join(OUT, f"pstore_time_u{TUSER}.json"), "w"), indent=1, default=str)
    res_s = json.dumps({k: v["median"] for k, v in meds.items()})
    logger.info(f"PSTORE_TIME_RESULT {res_s} chunks {res['passes']['store#0']['chunks']}")
    store.free()


# ==================================================================================================== the rebuild at large h (coordinator 12-04)
RB_HS = [int(x) for x in os.environ.get("PSTORE_RB_HS", "65536,262144,524288").split(",")]


def _op_timers(monkeypatch, store, views, sync):
    """wrap every op a rebuild issues: per name [calls, host enqueue ms, ms from enqueue end to device idle (sync_each)]"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    acc, mode = {}, {"sync_each": False}

    def wrap(name, fn):
        def call(*a, **k):
            if mode["sync_each"]:
                sync()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            t1 = time.perf_counter()
            if mode["sync_each"]:
                sync()
            t2 = time.perf_counter()
            e = acc.setdefault(name, [0, 0.0, 0.0])
            e[0] += 1
            e[1] += 1e3 * (t1 - t0)
            e[2] += 1e3 * (t2 - t1) if mode["sync_each"] else 0.0
            return out

        return call

    monkeypatch.setattr(PV, "gather_raw", wrap("gather_raw", PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", wrap("copy_runs", PS.copy_runs))
    monkeypatch.setattr(PS, "copy_multi", wrap("copy_multi", PS.copy_multi))
    monkeypatch.setattr(store, "_upload", wrap("h2d_upload", store._upload))
    monkeypatch.setattr(store, "_free", wrap("free", store._free))
    for nm in (
        "allocate_tensor_on_device",
        "typecast",
        "to_layout",
        "reshape",
        "embedding",
        "execute_trace",
        "copy_host_to_device_tensor",
    ):
        monkeypatch.setattr(ttnn, nm, wrap(nm, getattr(ttnn, nm)))
    kv, kb = views
    monkeypatch.setattr(kv, "_bcast", wrap("ag_sp_kv", kv._bcast))
    monkeypatch.setattr(kb, "_g_tp", wrap("ag_tp_keys", kb._g_tp))
    monkeypatch.setattr(kb, "_g_sp", wrap("ag_sp_keys", kb._g_sp))
    return acc, mode


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((R_, C_), _params(), id=f"rbtime-{R_}x{C_}")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(7200)
def test_p_store_rebuild_time(mesh_device, device_params, monkeypatch):
    """coordinator 12-04 (wire pb8: ~0.68 ms per 1k tokens of h): the rebuild at bind (an APC resume at h, PONE_STORE_REBUILD_BATCH=1) at
    large h, P NOT loaded: rel7's pool + key slabs at max_seq max(h) + CHUNK (junk bytes: timing only), the views (KVCache, BlockKeyCache
    of grid CHUNK) with P's CCL gathers. Per h: the bind at h (host / synced), each kind's rebuild_all host enqueue vs synced (reps), the
    host time per op inside one pass, and one pass with a sync around every op (each op's device time after its enqueue).
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    if (
        MODE == "mock"
    ):  # (the simulated Galaxy cannot capture a trace: lever 1's pieces run eagerly on their tables there)
        monkeypatch.setenv("PONE_STORE_REBUILD_CAPTURE", "0")
    pccl.configure()
    pccl.setup(mesh_device)
    maxseq = max(RB_HS) + CHUNK
    t0 = time.time()
    d = _D(mesh_device, maxseq=maxseq, layers=[2, 8, 14, 20], alloc_only=True)
    store = PS.PagedPStore(d, chunk_sizes=(CHUNK,))
    store.warm()
    kv = PV.KVCache(store)
    kv.set_broadcast(lambda t: pccl.all_gather(t, 2, SP_AXIS))
    kv.warm()
    kv.warm_rebuild_all()
    kb = PV.BlockKeyCache(store, CHUNK, maxseq)
    kb.set_gathers(lambda t: pccl.all_gather(t, 2, TP_AXIS), lambda t: pccl.all_gather(t, 2, SP_AXIS))
    kb.warm()
    kb.warm_rebuild_all()
    if RTRACE:  # (lever 1: the captured pieces; their persistent bytes reported)
        kv.set_broadcast_out(lambda t, out: pccl.all_gather(t, 2, SP_AXIS, out=out))
        kv.warm_rebuild_trace(capture=not RTRACE_LATE)
        kb.set_gathers_out(
            lambda t, out: pccl.all_gather(t, 2, TP_AXIS, out=out),
            lambda t, out: pccl.all_gather(t, 2, SP_AXIS, out=out),
        )
        kb.warm_rebuild_trace(capture=not RTRACE_LATE)
    store.attach_kv_cache(kv)
    store.attach_key_block(kb)
    n_late = store.capture_rebuild_traces() if RTRACE and RTRACE_LATE else None  # (the served boot's late captures)

    def sync():
        ttnn.synchronize_device(mesh_device)

    sync()
    res = dict(chunk=CHUNK, maxseq=maxseq, hs=RB_HS, user=USER, setup_s=round(time.time() - t0, 1), by_h={})
    if n_late is not None:
        res["rebuild_trace_late_captures"] = n_late
    res["flags"] = {
        k: os.environ.get(k, "0")
        for k in (
            "PONE_STORE_REBUILD_SEL",
            "PONE_STORE_REBUILD_TRACE",
            "PONE_STORE_REBUILD_KEYS_LOCALSEL",
            "PSTORE_RTRACE_LATE",
        )
    }
    if RTRACE:
        res["trace_mib_per_chip"] = dict(
            kv=round(kv.trace_bytes_per_chip() / 2**20, 2), keys=round(kb.trace_bytes_per_chip() / 2**20, 2)
        )
    reps = max(3, int(os.environ.get("PSTORE_REPS", "3")))
    for h in RB_HS:
        r = res["by_h"][str(h)] = {}
        store.bind(USER, None, 0, h + CHUNK)  # (the user's pages to h + CHUNK, scattered among the row's others)
        store.finish()
        sync()
        tb = time.perf_counter()
        store.bind(USER, None, h, h + CHUNK)  # (the server's path: rebuild_views at bind)
        tbh = time.perf_counter()
        sync()
        r["bind_ms"] = dict(host=round(1e3 * (tbh - tb), 2), synced=round(1e3 * (time.perf_counter() - tb), 2))
        for kind, fn in (("kv", lambda: kv.rebuild_all(h)), ("keys", lambda: kb.rebuild_all(h))):
            xs = []
            for _ in range(reps):
                sync()
                t = time.perf_counter()
                pieces = fn()
                th = time.perf_counter()
                sync()
                xs.append((1e3 * (th - t), 1e3 * (time.perf_counter() - t)))
            hs_, ss_ = sorted(x[0] for x in xs), sorted(x[1] for x in xs)
            r[kind] = dict(
                pieces=pieces,
                host=round(hs_[len(hs_) // 2], 2),
                synced=round(ss_[len(ss_) // 2], 2),
                host_ms_per_1k=round(hs_[len(hs_) // 2] / (h / 1024), 4),
                synced_ms_per_1k=round(ss_[len(ss_) // 2] / (h / 1024), 4),
                reps=[(round(a, 2), round(b, 2)) for a, b in xs],
            )
            with monkeypatch.context() as mp:
                acc, mode = _op_timers(mp, store, (kv, kb), sync)
                sync()
                fn()  # (one pass: host time per op)
                sync()
                r[kind]["ops_host_ms"] = {k: [v[0], round(v[1], 2)] for k, v in sorted(acc.items())}
                acc.clear()
                mode["sync_each"] = True
                fn()  # (one pass, a sync around every op: [calls, enqueue ms, device ms after the enqueue])
                sync()
                r[kind]["ops_sync_each_ms"] = {
                    k: [v[0], round(v[1], 2), round(v[2], 2)] for k, v in sorted(acc.items())
                }
        sf = store.finish()
        r["bind_stats"] = {k: v for k, v in sf.items() if "rebuild" in k}
        logger.info(f"PSTORE_RB h={h}: {json.dumps(r, default=str)}")
    json.dump(res, open(os.path.join(OUT, f"pstore_rbtime_{R_}x{C_}_{CHUNK}.json"), "w"), indent=1, default=str)
    logger.info(f"PSTORE_RESULT rbtime: {json.dumps(res, default=str)}")
    kv.free()
    kb.free()
    store.free()


# ==================================================================================================== the rebuild under a decode-like load
# (coordinator 12-04 ~07:10Z: g4f2 [M .44] resume binds 4.0 s p50 / 24.1 s p90 with REBUILD_TRACE + KEYS_LOCALSEL under decode load, eager
#  g4c 92 / 235 ms: a micro-repro. A second thread replays a decode-like trace and reads a token back (blocking) every ~40 ms while the
#  main thread binds at h; per arm (eager SEL / traced / traced LOCALSEL) the host time of each call type on the main thread.)
LOAD_PERIOD_MS = float(os.environ.get("PSTORE_LOAD_PERIOD_MS", "40"))
LOAD_STEP_MS = float(os.environ.get("PSTORE_LOAD_STEP_MS", "30"))
LOAD_OPS = int(os.environ.get("PSTORE_LOAD_OPS", "64"))
LOAD_ARMS = [a for a in os.environ.get("PSTORE_LOAD_ARMS", "eager,traced,traced_loc").split(",") if a]


class _DecodeLoad:
    """a decode-like load on a second thread: a step = ``k`` replays of a captured chain of LOAD_OPS elementwise adds (k sized at setup
    so a step is ~LOAD_STEP_MS of device time), then one blocking read of a tiny tensor (the token read-back); one step every
    LOAD_PERIOD_MS (the rest of the period idle on the host)"""

    def __init__(self, md, sync):
        import threading

        self.md, self.sync, self.keep = md, sync, []
        dram = ttnn.DRAM_MEMORY_CONFIG
        rep = ttnn.ReplicateTensorToMesh(md)

        def up(shape):
            return ttnn.from_torch(
                torch.ones(*shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=rep,
            )

        def buf(shape):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, dram)

        self.x, self.t32 = up([1, 1, 1024, 2048]), up([1, 1, 32, 32])
        self.y, self.z, self.tok = buf([1, 1, 1024, 2048]), buf([1, 1, 1024, 2048]), buf([1, 1, 32, 32])
        self._body()  # (eager: every program built before the capture)
        sync()
        self.tid = ttnn.begin_trace_capture(md, cq_id=0)
        self._body()
        ttnn.end_trace_capture(md, self.tid, cq_id=0)
        sync()
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            ttnn.execute_trace(md, self.tid, cq_id=0, blocking=False)
            sync()
            ts.append(1e3 * (time.perf_counter() - t))
        self.one_ms = sorted(ts)[1]
        self.k = max(1, int(round(LOAD_STEP_MS / max(self.one_ms, 0.01))))
        self.steps, self.step_ms, self._th = 0, [], None
        self._stop = threading.Event()

    def _keep(self, out, want):
        if out is not want:  # (an op that ignored output_tensor: its output kept for the trace's life)
            self.keep.append(out)

    def _body(self):
        a, b = self.y, self.z
        self._keep(ttnn.add(self.x, self.x, output_tensor=a), a)
        for _ in range(LOAD_OPS - 1):
            self._keep(ttnn.add(a, self.x, output_tensor=b), b)
            a, b = b, a
        self._keep(ttnn.add(self.t32, self.t32, output_tensor=self.tok), self.tok)

    def _run(self):
        period = LOAD_PERIOD_MS / 1e3
        while not self._stop.is_set():
            t = time.perf_counter()
            for _ in range(self.k):
                ttnn.execute_trace(self.md, self.tid, cq_id=0, blocking=False)
            ttnn.to_torch(ttnn.get_device_tensors(self.tok)[0])  # (the token read-back: blocking)
            dt = time.perf_counter() - t
            self.steps += 1
            self.step_ms.append(1e3 * dt)
            self._stop.wait(max(0.0, period - dt))

    def start(self):
        import threading

        self._stop.clear()
        self.steps, self.step_ms = 0, []
        self._th = threading.Thread(target=self._run, name="decode-load", daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=120)
            assert not self._th.is_alive(), "decode-load thread did not stop"
        self._th = None

    def free(self):
        ttnn.release_trace(self.md, self.tid)
        for t in [self.x, self.t32, self.y, self.z, self.tok, *self.keep]:
            if t.is_allocated():
                ttnn.deallocate(t)


def _call_timers(monkeypatch, views, main):
    """host ms of each call type on the main thread only (the load thread's calls pass through untimed): h2d into a live buffer
    (copy_host_to_device_tensor), h2d with an allocation (to_device), host tensors (from_torch), replays (execute_trace), allocations,
    frees, and the eager path's programs / gathers"""
    import threading

    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    acc = {}

    def wrap(name, fn):
        def call(*a, **k):
            if threading.get_ident() != main:
                return fn(*a, **k)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            e = acc.setdefault(name, [0, 0.0])
            e[0] += 1
            e[1] += 1e3 * (time.perf_counter() - t0)
            return out

        return call

    for nm in (
        "copy_host_to_device_tensor",
        "execute_trace",
        "to_device",
        "from_torch",
        "allocate_tensor_on_device",
        "deallocate",
        "typecast",
        "to_layout",
        "embedding",
    ):
        monkeypatch.setattr(ttnn, nm, wrap(nm, getattr(ttnn, nm)))
    monkeypatch.setattr(PV, "gather_raw", wrap("gather_raw", PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", wrap("copy_runs", PS.copy_runs))
    monkeypatch.setattr(PS, "copy_multi", wrap("copy_multi", PS.copy_multi))
    for v in views:
        for a in ("_bcast", "_g_tp", "_g_sp"):
            if getattr(v, a, None) is not None:
                monkeypatch.setattr(v, a, wrap(f"gather{a}", getattr(v, a)))
    return acc


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((R_, C_), _params(), id=f"rbload-{R_}x{C_}")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(7200)
def test_p_store_rebuild_load(mesh_device, device_params, monkeypatch):
    """the bind at h (rebuild_views, the server's path) with and without a decode-like load on a second thread (_DecodeLoad), arms
    ``eager`` (PONE_STORE_REBUILD_TRACE=0, SEL=1), ``traced`` (TRACE=1, LOCALSEL 0) and ``traced_loc`` (TRACE=1, LOCALSEL 1), one process
    (two BlockKeyCaches: their traces captured with LOCALSEL 0 / 1): per (arm, h, load) the bind's host / synced ms, its pieces, the host
    ms of every call type on the main thread (``other`` = the rest of the host time), the load's steps during the bind and their ms.
    P not loaded (timing only, junk bytes, as test_p_store_rebuild_time)."""
    import threading

    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as pccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

    if MODE == "mock":
        pytest.skip("the decode-like load is a captured trace: device only (the simulated Galaxy cannot capture)")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_SEL", "1")
    pccl.configure()
    pccl.setup(mesh_device)
    maxseq = max(RB_HS) + CHUNK
    t0 = time.time()
    d = _D(mesh_device, maxseq=maxseq, layers=[2, 8, 14, 20], alloc_only=True)
    store = PS.PagedPStore(d, chunk_sizes=(CHUNK,))
    store.warm()
    kv = PV.KVCache(store)
    kv.set_broadcast(lambda t: pccl.all_gather(t, 2, SP_AXIS))
    kv.warm()
    kv.warm_rebuild_all()
    kv.set_broadcast_out(lambda t, out: pccl.all_gather(t, 2, SP_AXIS, out=out))
    kv.warm_rebuild_trace()
    kbs = {}
    for loc in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_KEYS_LOCALSEL", loc)
        kb = PV.BlockKeyCache(store, CHUNK, maxseq)
        kb.set_gathers(lambda t: pccl.all_gather(t, 2, TP_AXIS), lambda t: pccl.all_gather(t, 2, SP_AXIS))
        kb.warm()
        kb.warm_rebuild_all()
        kb.set_gathers_out(
            lambda t, out: pccl.all_gather(t, 2, TP_AXIS, out=out),
            lambda t, out: pccl.all_gather(t, 2, SP_AXIS, out=out),
        )
        kb.warm_rebuild_trace()
        kbs[loc] = kb
    monkeypatch.setenv("PONE_STORE_REBUILD_KEYS_LOCALSEL", "0")
    store.attach_kv_cache(kv)

    def sync():
        ttnn.synchronize_device(mesh_device)

    load = _DecodeLoad(mesh_device, sync)
    sync()
    res = dict(
        chunk=CHUNK,
        maxseq=maxseq,
        hs=RB_HS,
        user=USER,
        setup_s=round(time.time() - t0, 1),
        load=dict(
            period_ms=LOAD_PERIOD_MS,
            step_ms_target=LOAD_STEP_MS,
            ops=LOAD_OPS,
            replay_ms=round(load.one_ms, 3),
            replays_a_step=load.k,
        ),
        arms={},
    )
    logger.info(f"PSTORE_RBLOAD setup: {json.dumps(res, default=str)}")
    arm_env = {"eager": ("0", "0"), "traced": ("1", "0"), "traced_loc": ("1", "1")}
    reps = max(1, int(os.environ.get("PSTORE_REPS", "2")))
    main = threading.get_ident()
    for arm in LOAD_ARMS:
        trace_on, loc = arm_env[arm]
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", trace_on)
        store.attach_key_block(kbs[loc])
        ra = res["arms"][arm] = {}
        for h in RB_HS:
            for loaded in (False, True):
                rows = []
                for _ in range(reps):
                    store.bind(USER, None, 0, h + CHUNK)  # (the user's pages to h + CHUNK)
                    store.finish()
                    sync()
                    if loaded:
                        load.start()
                        time.sleep(0.5)  # (steady state: a few load steps queued / done)
                    s0 = load.steps
                    with monkeypatch.context() as mp:
                        acc = _call_timers(mp, (kv, kbs[loc]), main)
                        tb = time.perf_counter()
                        store.bind(USER, None, h, h + CHUNK)  # (the server's path: rebuild_views at bind)
                        tbh = time.perf_counter()
                    steps_in = load.steps - s0
                    step_ms = list(load.step_ms[s0 : load.steps])
                    if loaded:
                        load.stop()
                    sync()
                    tsy = time.perf_counter()
                    sf = store.finish()
                    host = 1e3 * (tbh - tb)
                    timed = sum(v[1] for v in acc.values())
                    pcs = int(sf.get("rebuild_kv_pieces", 0)) + int(sf.get("rebuild_key_pieces", 0))
                    rows.append(
                        dict(
                            host_ms=round(host, 2),
                            synced_ms=round(1e3 * (tsy - tb), 2),
                            host_ms_per_1k=round(host / (h / 1024), 4),
                            pieces=pcs,
                            calls={k: [v[0], round(v[1], 2)] for k, v in sorted(acc.items())},
                            other_ms=round(host - timed, 2),
                            eager_pieces=int(sf.get("rebuild_eager_pieces", 0)),
                            load_steps=steps_in,
                            load_step_ms=[round(x, 1) for x in step_ms[:8]],
                        )
                    )
                key = f"{h}/{'load' if loaded else 'idle'}"
                ra[key] = rows
                logger.info(
                    f"PSTORE_RBLOAD {arm} h={h} {'load' if loaded else 'idle'}: {json.dumps(rows, default=str)}"
                )
    json.dump(res, open(os.path.join(OUT, f"pstore_rbload_{R_}x{C_}_{CHUNK}.json"), "w"), indent=1, default=str)
    logger.info(f"PSTORE_RESULT rbload: {json.dumps(res, default=str)}")
    load.free()
    kv.free()
    for kb in kbs.values():
        kb.free()
    store.free()
