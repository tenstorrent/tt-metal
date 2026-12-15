# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS41F-0178 #1 (12-15) DNIJ_RESTORE_PAGES=1: a restored chunk's SLOT CACHES from a device record of their pages.

A restored chunk's writes (the restore-inventory probe, 12-14 23:17, postmortem DS41F-0178) land in 8 persistent
tensors: each KV source's compressed KV slab and its served index keys (TtServedRows: ``slab``, ``served`` and the
``mirrors``) and the 4 CP2 export tensors. The slot caches hold, for chunk q (a chunk-aligned start), the local
compressed rows [q stripe / r, (q + 1) stripe / r) of batch slot x layers + layer on EVERY chip (TtServedRows.__init__:
rows = chunks x stripe; CacheSlab.slice_rows: page b rows + lo) -- the same page range on every chip, each chip its
own bytes (TP-dedup ckv: 1/32 of the rows a chip; served keys SP-sharded: 1/8). So:

* capture (``capture``): after a chunk the host store admits is computed, or after an old-path restore, copy those
  pages into one record tensor per page class (bf16 x 512 rows, uint8 x 192 rows) -- a page copy a source geometry;
* restore (``restore``): copy them back -- ONE ``page_copy_many`` a destination geometry (4) instead of the ~48 ops of
  the cache writes (embedding by the server-order table, reshapes, fp8 encode, update_padded_kv_cache) -- and bump
  every cache's version as ``_put`` does (index_keys trusts nothing decoded in an earlier chunk: the epoch).

Bytes: the pages are what the writes leave, so a restore from them is byte-exact by construction. The CP2 export is
NOT taken this way: it is the same on all 32 chips (RmWriter writes identically on every chip), so its pages would be
stored 32 times; its entries and keys still come from the gathered record (``export_restored``).
"""

from __future__ import annotations

import functools
import os

import ttnn

ENV_PAGES = "DNIJ_RESTORE_PAGES"
ENV_XPAGES = "DNIJ_RESTORE_XPAGES"  # 1 (with DNIJ_RESTORE_PAGES=1): the CP2 export rows by page copy too (export_paged)


def enabled() -> bool:
    return os.environ.get(ENV_PAGES, "0") == "1"


def xpages_enabled() -> bool:
    return os.environ.get(ENV_XPAGES, "0") == "1"


def _pc():
    from models.demos.deepseek_v41_flash_d_p.tt import page_copy

    return page_copy


def targets(rt, st) -> list:
    """[(cache, CacheSlab)] of every slot-cache page a write of a KV source lands in, in a fixed order: each source's
    ckv then index keys; per cache its bf16 slab (not under INDEX_K_SOURCE=served), then served + mirrors (fp8)."""
    out = []
    for i in rt.sources:
        cc = st.compress[i]
        for cache in (cc.ckv, cc.index_k):
            if cache.k8 is not None or getattr(cache, "table", None) is not None:
                raise NotImplementedError("restore pages: INDEX_K_COPY=bfp8 / STATIC_TABLES=on caches are not covered")
            ts = []
            if cache.slab is not None:
                ts.append(cache.slab)
            if cache.fp8:
                ts += [cache.served, *cache.mirrors]
            if not ts:
                raise RuntimeError(f"restore pages: layer {i} cache has no target slab")
            out += [(cache, t) for t in ts]
    return out


def runs(rt, st, start: int, end: int) -> list:
    """[(cache, CacheSlab, first page, pages)] the chunk [start, end) occupies -- the same on every chip."""
    out = []
    for cache, t in targets(rt, st):
        g = cache.geo
        if start % g.chunk or end - start != g.chunk:
            raise ValueError(f"restore pages: chunk [{start}, {end}) is not one aligned chunk of {g.chunk}")
        n = cache.stripe // cache.ratio
        lo = (start // g.chunk) * n
        if n * cache.ratio != cache.stripe or t.rows != cache.crows or lo + n > t.rows:
            raise RuntimeError(f"restore pages: geometry (stripe {cache.stripe}, r {cache.ratio}, rows {t.rows})")
        out.append((cache, t, t.batch * t.rows + lo, n))
    return out


def _cls(t) -> tuple:
    return (str(t.tensor.dtype), int(t.width))


def _grouped(segs: list, side: int) -> int:
    """page_copy_many of ``segs`` [(src, dst, s0, d0, n)], one call per geometry of side 0 (sources) or 1 (dests);
    returns the calls made."""
    pc = _pc()
    groups = {}
    for s in segs:
        groups.setdefault(pc._geo(s[side]), []).append(s)
    for g in groups.values():
        pc.page_copy_many(g)
    return len(groups)


def capture(rt, st, start: int, end: int) -> dict:
    """{page class: (record tensor [1, 1, P, width] DRAM interleaved, page bytes x P a chip)} of the chunk's pages."""
    pc = _pc()
    rs = runs(rt, st, start, end)
    classes = {}
    for cache, t, p0, n in rs:
        classes.setdefault(_cls(t), []).append((t, p0, n))
    out, segs = {}, []
    for k, items in classes.items():
        t0 = items[0][0].tensor
        P = sum(n for _, _, n in items)
        rec = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, P, int(t0.shape[-1])]),
            t0.dtype,
            ttnn.ROW_MAJOR_LAYOUT,
            t0.device(),
            ttnn.DRAM_MEMORY_CONFIG,
        )
        o = 0
        for t, p0, n in items:
            segs.append((t.tensor, rec, p0, o, n))
            o += n
        out[k] = (rec, P * pc._page_bytes(rec))
    _grouped(segs, 0)
    return out


def restore(rt, st, start: int, end: int, recs: dict) -> int:
    """The chunk's slot-cache pages from ``recs`` ({page class: record tensor}, ``capture``'s layout); returns the
    page_copy_many calls made. Bumps each cache's version once (as ``TtServedRows._put``)."""
    rs = runs(rt, st, start, end)
    offs, segs, caches = {}, [], []
    for cache, t, p0, n in rs:
        k = _cls(t)
        rec = recs[k]
        o = offs.get(k, 0)
        if o + n > int(rec.shape[-2]):
            raise RuntimeError(f"restore pages: record class {k} has {int(rec.shape[-2])} pages, need {o + n}")
        segs.append((rec, t.tensor, o, p0, n))
        offs[k] = o + n
        if not any(c is cache for c in caches):
            caches.append(cache)
    for k, rec in recs.items():
        if offs.get(k, 0) != int(rec.shape[-2]):
            raise RuntimeError(f"restore pages: record class {k} pages {int(rec.shape[-2])} != used {offs.get(k, 0)}")
    calls = _grouped(segs, 1)
    for c in caches:
        c.version += 1
    return calls


def export_restored(rt, st, kv, slot: int, start: int, xe: dict, xk: dict, nk: dict) -> int:
    """What the write taps (runtime._on_write, lean restore 3) do for a restored chunk, without the cache writes: each
    source's CP2 entry halves (``xe[layer]`` = [h0, h1]) and keys (``xk[layer]``: the record's keys in the export's chip
    order, DNIJ_RESTORE_XK; else ``nk[layer]``: the natural keys [1, 1, n, 128] bf16, tiled + rounded to bfp8 here, as
    the tap does) -> the export. Consumes what it writes. Returns the key pieces written by chip (XK)."""
    from models.demos.deepseek_v3_d_p.tt.v41.kv_export import _write_entry_halves

    exp = kv.export
    nxk = 0
    for i in rt.sources:
        cache = st.compress[i].ckv
        ratio = int(cache.ratio)
        n, e0 = rt.chunk_size // ratio, int(start) // ratio
        if e0 + n > exp.max_seq_len // ratio:
            raise RuntimeError(f"restore pages: layer {i} rows [{e0}, {e0 + n}) past the export")
        hk = xk.pop(i, None)
        k8 = None
        if hk is None:
            rows = nk.pop(i)
            t = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rows)
            k8 = ttnn.typecast(t, ttnn.bfloat8_b)
            ttnn.deallocate(t)
        else:
            nxk += 1
        ent, idx_t = (exp.ent2, exp.idx2) if ratio == 2 else (exp.ent1, exp.idx1)
        try:
            _write_entry_halves(
                exp,
                rt.writer,
                exp.ent_batch(slot, i),
                e0,
                n,
                xe.pop(i),
                k8,
                ratio=ratio,
                ent=ent,
                idx=idx_t,
                host_keys=hk,
            )
        finally:
            if k8 is not None:
                ttnn.deallocate(k8)
    return nxk


# ---- DS41F-0178 #1b (12-15) DNIJ_RESTORE_XPAGES=1: a restored chunk's export rows by page copy as well -----------------
# export_restored writes each source's CP2 entry halves with update_padded_kv_cache (bf16 ROW_MAJOR; every chip lands on
# local row r, RmWriter) and its keys with to_layout + typecast + fill_cache_for_user_ (bfp8 TILE): ~45 ops a chunk, after
# 8 + 4 slices of the gathered record. All are whole-page copies into tensors that hold the same bytes on every chip
# (kv_export: init_kvpe_cache, replicated): an RM entry row is one 1 KiB page, a key tile row is 4 bfp8 tiles. So the
# gathered record (``_replicated``'s ``full``: the same rows on every chip) is copied straight into the export pages: the
# entries from the 512-wide buffer, the keys after ONE tilize + bfp8 typecast of the whole 128-wide buffer (bfp8_b shares an
# exponent only within a row's 16-value group, so a row encodes alike wherever it sits; every block starts on a tile row).

_T = 32


@functools.lru_cache(maxsize=4096)
def _chip_runs(e0: int, n: int, ic: int, S2: int) -> tuple:
    from models.demos.deepseek_v3_d_p.tt.v41.kv_export import idx_chip_runs

    return tuple(
        (int(row), tuple((int(lo), int(hi)) for lo, hi in blocks)) for row, blocks in idx_chip_runs(e0, n, ic, S2)
    )


@functools.lru_cache(maxsize=4096)
def _block_writes(e0: int, n: int, ic: int, S2: int) -> tuple:
    from models.demos.deepseek_v3_d_p.tt.v41.kv_export import idx_block_writes

    return tuple((int(lo), int(hi), int(row)) for lo, hi, row in idx_block_writes(e0, n, ic, S2))


def _tiles(idx_t, b: int, src_row: int, dst_row: int, rows: int) -> tuple:
    """(idx tensor, src tile page, dst tile page, tile pages) of ``rows`` key rows at ``src_row`` of the tilized record into
    rows [dst_row, + rows) of batch ``b`` (TILE pages in row-major tile order: (b TR + tile row) TW + tile column)."""
    if src_row % _T or dst_row % _T or rows % _T:
        raise RuntimeError(f"restore xpages: key rows {src_row} -> {dst_row} x {rows} are not on tile rows")
    TR, TW = int(idx_t.shape[2]) // _T, int(idx_t.shape[3]) // _T
    return (idx_t, src_row // _T * TW, (b * TR + dst_row // _T) * TW, rows // _T * TW)


def export_segments(rt, st, kv, slot: int, start: int, ents: dict, keys: dict, ic: int) -> tuple:
    """Pure geometry: ([(ent tensor, src row page, dst row page, pages)], [(idx tensor, src tile page, dst tile page,
    pages)]) of the chunk at ``start``. ``ents`` {("xe", layer, half): (first row, rows)} and ``keys`` {("xk" | "nk",
    layer): (first row, rows)} place the pieces in the gathered 512- / 128-wide record. Entries: half c of source i into
    rows [c S2 + e0 / 2, + n / 2) of batch ent_batch(slot, i) (as _write_entry_halves). Keys "xk" (the record's keys in
    idx_chip_order) one chip run at a time (as _write_keys_runs); keys "nk" (natural order) one block at a time
    (idx_block_writes: what _write_idx_blocks and _write_keys_cp2's chip-major halves both land)."""
    exp = kv.export
    eseg, kseg = [], []
    for i in rt.sources:
        ratio = int(st.compress[i].ckv.ratio)
        n, e0 = rt.chunk_size // ratio, int(start) // ratio
        if e0 + n > exp.max_seq_len // ratio or e0 % _T or n % (2 * _T):
            raise RuntimeError(f"restore xpages: layer {i} rows [{e0}, {e0 + n}) (ratio {ratio})")
        ent, idx_t = (exp.ent2, exp.idx2) if ratio == 2 else (exp.ent1, exp.idx1)
        b, S2 = int(exp.ent_batch(slot, i)), exp.max_seq_len // ratio // 2
        R = int(ent.shape[2])
        for c in (0, 1):
            o, m = ents[("xe", i, c)]
            if m != n // 2:
                raise RuntimeError(f"restore xpages: layer {i} half {c} has {m} rows, want {n // 2}")
            eseg.append((ent, int(o), b * R + c * S2 + e0 // 2, n // 2))
        if ("xk", i) in keys:
            o, m = keys[("xk", i)]
            off = 0
            for row, blocks in _chip_runs(e0, n, ic, S2):
                cnt = sum(hi - lo for lo, hi in blocks)
                kseg.append(_tiles(idx_t, b, int(o) + off, row, cnt))
                off += cnt
        else:
            o, m = keys[("nk", i)]
            for lo, hi, row in _block_writes(e0, n, ic, S2):
                kseg.append(_tiles(idx_t, b, int(o) + lo, row, hi - lo))
        if m != n:
            raise RuntimeError(f"restore xpages: layer {i} keys have {m} rows, want {n}")
    return eseg, kseg


def export_paged(rt, st, kv, slot: int, start: int, full512, ents: dict, full128, keys: dict) -> tuple:
    """The chunk's CP2 export rows from the gathered record (``full512`` / ``full128``: _replicated's buffers, not
    consumed) by page copy: (page_copy_many calls, sources whose keys came in idx_chip_order)."""
    from models.demos.deepseek_v3_d_p.tt.v41.kv_export import index_split_chunk

    eseg, kseg = export_segments(rt, st, kv, slot, start, ents, keys, index_split_chunk())
    calls = _grouped([(full512, t, s0, d0, n) for t, s0, d0, n in eseg], 1)
    t = ttnn.to_layout(full128, ttnn.TILE_LAYOUT)
    try:
        k8 = ttnn.typecast(t, ttnn.bfloat8_b)
    finally:
        ttnn.deallocate(t)
    try:
        calls += _grouped([(k8, it, s0, d0, n) for it, s0, d0, n in kseg], 1)
    finally:
        ttnn.deallocate(k8)
    return calls, sum(1 for k in keys if k[0] == "xk")
