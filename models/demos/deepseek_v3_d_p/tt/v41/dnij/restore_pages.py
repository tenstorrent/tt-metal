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

import os

import ttnn

ENV_PAGES = "DNIJ_RESTORE_PAGES"


def enabled() -> bool:
    return os.environ.get(ENV_PAGES, "0") == "1"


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
