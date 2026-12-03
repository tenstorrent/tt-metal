"""P_ZC (zero-conversion restore, RESTORE_ZERO_COPY_DESIGN.md): P emits the KV state in D's storage format and layout so D writes bytes as they are.
This module is the host-side reference / packer (numpy only, torch optional): it defines the D-side layouts P must reproduce and the v2 wire records.
The device re-layout on P (fp8 typecast, page re-layout, key dequant + column split) must produce exactly these bytes (device tests later).

D layouts reproduced (wt/two_node_full, D 5d605454160):
- compressed latents: one pool, ``kv_paged.PageLayout``: a page = page_tokens (128) context tokens = rows [src2: 64 | src8: 64 | src14: 64 | src20: 128]
  (ratios 2,2,2,1) x 512, fp8_e4m3 (DSV41_POOL_DTYPE=fp8). Entry j of source s lives in page (j * r_s) // P at row row_offset(s) + j % (P / r_s).
  P ships LOGICAL page blocks: block k = the 320 rows of the request's k-th page in that order; D writes block k at physical page pt[k]
  (``page_table_row[k] * rows_per_page``): P needs no page ids.
- index keys: carried ``L{lid}.keys`` slab, bf16, column split over ``cols`` chips: entry e at column e % cols, row e // cols
  (``two_node_state.keys_to_slab_cols``), values = ``unpack_row192`` (fp8 x scale -> bf16) of P's row192 records.
- window at n: halo [128, 512] bf16 in POSITION order (row i = position n - 128 + i, zeros below 0: ``window_to_halo`` with cap = n) and the decode ring rows
  [ring_rows, 512] in slot order (slot p % ring_rows for p in [n - 128, n): ``ring_writes`` with cap = n_tokens = n), fp8 like the pool.

Wire v2 (proposal; pf2X owns the D reader): the REC frame with the same 24-byte sub-header struct (cfg, layer, rsv u16, pos_start u32, n_rec u32,
rec_bytes u32, seq u32, rsv u32), new cfg ids:
  5 PAGE   : pos_start = first logical page k0, n_rec = pages, rec_bytes = rows_per_page * 512 (fp8 bytes), layer = 0
  6 KEYCOL : layer = owner layer, rsv u16 = column, pos_start = first slab row, n_rec = rows, rec_bytes = 256 (128 bf16)
  7 HALO   : layer, pos_start = n, n_rec = 128, rec_bytes = 1024 (bf16 rows, position order)
  8 RING   : layer, pos_start = n, n_rec = ring_rows, rec_bytes = 512 (fp8 rows, slot order)
"""
import struct
import zlib

import numpy as np

PAGE_TOKENS = 128
SOURCES = (2, 8, 14, 20)
RATIOS = (2, 2, 2, 1)
HEAD = 512
KEY_DIM = 128
WIN = 128
CFG_PAGE, CFG_KEYCOL, CFG_HALO, CFG_RING = 5, 6, 7, 8
CFG_HALOM = 12  # (pfrate 11-30, P_ZC_HALO_M: the halo at m = floor512(n) of a no-tail request, for D's APC import of [0, m); same body as HALO)
MAX_KEYCOL_BYTES = 4 << 20  # (one KEYCOL record's body, well under frames.MAX_PAYLOAD)
SUB = struct.Struct("<BBHIIIII")


def rows_per_page(page_tokens=PAGE_TOKENS, ratios=RATIOS):
    return sum(page_tokens // r for r in ratios)


def row_offset(src_pos, page_tokens=PAGE_TOKENS, ratios=RATIOS):
    return sum(page_tokens // r for r in ratios[:src_pos])


# ---- latents -> logical page blocks ------------------------------------------------------------------------------------------------------------------------
def page_blocks(lat, n_tokens, first_token=0, page_tokens=PAGE_TOKENS, sources=SOURCES, ratios=RATIOS, row_bytes=HEAD):
    """lat: {src layer: uint8 [entries, row_bytes]} = the source's rows for entries [first_token / r, ...) (fp8 bytes, natural entry order).
    -> (k0, uint8 [n_pages, rows_per_page, row_bytes]) for the pages covering tokens [first_token, n_tokens); rows of entries past n_tokens are zero
    (D's own pages are zero there too: the scatter writes only real entries, the page was allocated zero) - the caller ships whole pages.
    first_token must be page aligned (deltas start at ship_from, a multiple of 512)."""
    assert first_token % page_tokens == 0, f"first_token {first_token} is not a multiple of {page_tokens}"
    k0 = first_token // page_tokens
    k1 = -(-n_tokens // page_tokens)
    rpp = rows_per_page(page_tokens, ratios)
    out = np.zeros((k1 - k0, rpp, row_bytes), dtype=np.uint8)
    for s_pos, (src, r) in enumerate(zip(sources, ratios)):
        a = np.asarray(lat[src], dtype=np.uint8).reshape(-1, row_bytes)
        per = page_tokens // r
        e0 = first_token // r
        n_ent = min(
            n_tokens // r - e0, a.shape[0]
        )  # complete groups only (the partial group is D's lat_buf, shipped separately)
        off = row_offset(s_pos, page_tokens, ratios)
        for k in range(k1 - k0):
            lo, hi = k * per, min((k + 1) * per, n_ent)
            if hi > lo:
                out[k, off : off + hi - lo] = a[lo:hi]
    return k0, out


def write_blocks(pool, page_table_row, k0, blocks, page_tokens=PAGE_TOKENS, ratios=RATIOS):
    """REFERENCE of the D writer (tests): pool uint8 [num_pages * rows_per_page, row_bytes]; block i -> physical page page_table_row[k0 + i]."""
    rpp = rows_per_page(page_tokens, ratios)
    for i in range(blocks.shape[0]):
        p = int(page_table_row[k0 + i])
        pool[p * rpp : (p + 1) * rpp] = blocks[i]
    return pool


def scatter_reference(
    pool, page_table_row, lat, n_tokens, first_token=0, page_tokens=PAGE_TOKENS, ratios=RATIOS, sources=SOURCES
):
    """REFERENCE of D's addressing (kv_paged.PageLayout.phys_rows): every real entry row written at its physical row."""
    rpp = rows_per_page(page_tokens, ratios)
    pt = np.asarray(page_table_row, dtype=np.int64)
    for s_pos, (src, r) in enumerate(zip(sources, ratios)):
        a = np.asarray(lat[src], dtype=np.uint8)
        per = page_tokens // r
        e0 = first_token // r
        n_ent = min(n_tokens // r - e0, a.shape[0])
        ent = np.arange(e0, e0 + n_ent)
        phys = pt[(ent * r) // page_tokens] * rpp + row_offset(s_pos, page_tokens, ratios) + ent % per
        pool[phys] = a[:n_ent]
    return pool


# ---- keys -> D's slab columns ------------------------------------------------------------------------------------------------------------------------------
def unpack_row192_np(rows_u8):
    """uint8 [n, 192] -> float32 [n, 128]: float(e4m3[i]) * scale (needs ml_dtypes or torch for the e4m3 decode)."""
    r = np.asarray(rows_u8, dtype=np.uint8).reshape(-1, 192)
    q = _e4m3_to_f32(r[:, :KEY_DIM])
    sc = r[:, KEY_DIM : KEY_DIM + 4].copy().view(np.float32).reshape(-1, 1)
    return q * sc


_E4M3_F32 = None


def _e4m3_to_f32(u8):
    """OCP float8_e4m3fn decode (no inf; 0x7f/0xff = NaN) via a 256-entry table (the key columns of a 1M catch-up decode ~100 M bytes)."""
    global _E4M3_F32
    if _E4M3_F32 is None:
        _E4M3_F32 = _e4m3_to_f32_formula(np.arange(256, dtype=np.uint8))
    return _E4M3_F32[np.asarray(u8, dtype=np.uint8)]


def _e4m3_to_f32_formula(u8):
    u = np.asarray(u8, dtype=np.uint8).astype(np.int32)
    s = np.where(u & 0x80, -1.0, 1.0).astype(np.float32)
    e = (u >> 3) & 0xF
    m = (u & 0x7).astype(np.float32)
    val = np.where(e == 0, m / 8.0 * 2.0**-6, (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0)).astype(
        np.float32
    )
    val = np.where((e == 0xF) & ((u & 0x7) == 0x7), np.nan, val)
    return s * val


def f32_to_bf16_bits(x):
    """round-to-nearest-even float32 -> bf16 bit pattern (uint16), as torch's .to(bfloat16)."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    rnd = ((b >> 16) & 1) + 0x7FFF
    out = ((b + rnd) >> 16).astype(np.uint16)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    return np.where(nan, np.uint16(0x7FC0), out)


def key_columns(row192_u8, cols, row0_entry=0):
    """P's row192 records of entries [row0_entry, row0_entry + n) -> [cols] of (first slab row, uint16 bf16 bits [rows_c, 128]): D's keys_to_slab_cols(unpack_row192(.))
    layout (entry e at column e % cols, slab row e // cols). row0_entry must be a multiple of cols (chunk edges are 32-aligned); n may be anything (the last chunk ends at n):
    then the columns get different row counts, as D's assembler expects for the complete groups up to n."""
    assert row0_entry % cols == 0, f"key entry {row0_entry} is not a multiple of {cols} columns"
    k = f32_to_bf16_bits(unpack_row192_np(row192_u8))
    return [(row0_entry // cols, np.ascontiguousarray(k[c::cols])) for c in range(cols)]


# ---- window state at n ------------------------------------------------------------------------------------------------------------------------------------
def halo_at(ring128, n):
    """P's ring view at n ([128, 512], slot p % 128 = position p, as ``ring_host(n)``) -> D's halo [128, 512] in position order (row i = position n - 128 + i,
    zero rows below position 0) = two_node_state.window_to_halo(ring, cap=n)."""
    w = np.asarray(ring128).reshape(WIN, -1)
    idx = np.array([(n - WIN + i) % WIN for i in range(WIN)])
    h = w[idx].copy()
    if n < WIN:
        h[: WIN - n] = 0
    return h


def ring_slots(ring128, n, ring_rows):
    """-> [ring_rows, 512]: slot p % ring_rows = position p for p in [max(0, n - 128), n), other slots zero (= the rows two_node_state.ring_writes(win, cap=n, n_tokens=n, ...)
    writes, laid out in D's ring-slot order so D writes the whole ring region of the slot in one piece)."""
    w = np.asarray(ring128).reshape(WIN, -1)
    out = np.zeros((ring_rows, w.shape[1]), dtype=w.dtype)
    for p in range(max(0, n - WIN), n):
        out[p % ring_rows] = w[p % WIN]
    return out


# ---- v2 records ----------------------------------------------------------------------------------------------------------------------------------------
def rec(cfg, layer, pos_start, n_rec, rec_bytes, seq, body, rsv=0):
    assert len(body) == n_rec * rec_bytes, (cfg, len(body), n_rec, rec_bytes)
    return SUB.pack(cfg, layer, rsv, pos_start, n_rec, rec_bytes, seq, 0) + bytes(body)


def unrec(payload):
    cfg, layer, rsv, pos, n, rb, seq, _ = SUB.unpack_from(payload, 0)
    body = memoryview(payload)[SUB.size :]
    if len(body) != n * rb:
        raise ValueError("v2 record length")
    return dict(cfg=cfg, layer=layer, rsv=rsv, pos=pos, n=n, rb=rb, seq=seq, body=body)


def page_records(k0, blocks, seq0=0, max_payload=8 << 20):
    """split page blocks into PAGE records of at most max_payload bytes"""
    rb = blocks.shape[1] * blocks.shape[2]
    per = max(1, (max_payload - SUB.size) // rb)
    out, seq = [], seq0
    for a in range(0, blocks.shape[0], per):
        b = blocks[a : a + per]
        out.append(rec(CFG_PAGE, 0, k0 + a, b.shape[0], rb, seq, b.tobytes()))
        seq += 1
    return out


class PageAssembler:
    """Streaming page blocks: P's export delivers each source's rows chunk by chunk with chunk edges that are NOT page aligned (the exact tail starts at a
    32-aligned last_start); a page is complete when every source has all its rows. feed() rows in entry order per source, pop() complete pages, flush() the
    last partial page (zero rows past the real entries, as D's freshly allocated page)."""

    def __init__(self, first_token=0, page_tokens=PAGE_TOKENS, sources=SOURCES, ratios=RATIOS, row_bytes=HEAD):
        assert first_token % page_tokens == 0, first_token
        self.P, self.sources, self.ratios, self.rb = page_tokens, tuple(sources), tuple(ratios), row_bytes
        self.k_next = first_token // page_tokens  # next page to emit
        self.e_next = {s: first_token // r for s, r in zip(self.sources, self.ratios)}  # next entry expected per source
        self.buf = {s: [] for s in self.sources}  # pending row arrays per source (entries [page k_next start, e_next))
        self.rpp = rows_per_page(page_tokens, ratios)

    def feed(self, src, entry0, rows):
        rows = np.asarray(rows, dtype=np.uint8).reshape(-1, self.rb)
        if entry0 != self.e_next[src]:
            raise ValueError(
                f"source {src}: rows start at entry {entry0}, expected {self.e_next[src]} (rows must arrive in order, without gaps)"
            )
        if rows.shape[0]:
            self.buf[src].append(rows)
            self.e_next[src] += rows.shape[0]

    def _pages_ready(self):
        return min(self.e_next[s] * r // self.P for s, r in zip(self.sources, self.ratios)) - self.k_next

    def _take(self, n_pages, final_entries=None):
        out = np.zeros((n_pages, self.rpp, self.rb), dtype=np.uint8)
        for s_pos, (s, r) in enumerate(zip(self.sources, self.ratios)):
            per = self.P // r
            have = np.concatenate(self.buf[s]) if self.buf[s] else np.zeros((0, self.rb), dtype=np.uint8)
            take = min(n_pages * per, have.shape[0])
            off = row_offset(s_pos, self.P, self.ratios)
            blk = np.zeros((n_pages * per, self.rb), dtype=np.uint8)
            blk[:take] = have[:take]
            out[:, off : off + per] = blk.reshape(n_pages, per, self.rb)
            rest = have[take:]
            self.buf[s] = [rest] if rest.shape[0] else []
        k0 = self.k_next
        self.k_next += n_pages
        return k0, out

    def pop(self):
        """-> (k0, blocks [n, rows_per_page, row_bytes]) of every complete page, or None"""
        n = self._pages_ready()
        return self._take(n) if n > 0 else None

    def flush(self, n_tokens):
        """the pages up to ceil(n_tokens / page_tokens), the last one partial (zeros past the real entries)"""
        last = -(-n_tokens // self.P)
        n = last - self.k_next
        return self._take(n) if n > 0 else None


def bf16_to_e4m3_np(bits):
    """COPY of D's own conversion (pfdec, branch ssinghal/dsv4p1-zc-writer tt/two_node_zc_writer.py:bf16_to_e4m3_np = paged_kernels/row_scatter.cpp bf16_to_e4m3; matches D's
    device kernel on all 65,536 bf16 patterns [M pfdec .46]): uint16 bf16 bit patterns (any shape) -> uint8 e4m3fn bytes: RNE, saturating at 448 (0x7E), inf -> +-0x7E,
    NaN -> +-0x7F, bf16 subnormals (exponent 0) -> +-0, e4m3 subnormals by shift with RNE. (torch's float8_e4m3fn cast differs: out-of-range -> NaN, not saturation.)
    """
    b = np.asarray(bits, dtype=np.uint32)
    sign = (b >> 8) & 0x80
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    ef = e.astype(np.int32) - 127 + 7
    mant = m >> 4
    rem = m & 0xF
    v = (ef.astype(np.int64) << 3) | mant
    up = (rem > 8) | ((rem == 8) & ((mant & 1) == 1))
    v = v + up
    v = np.minimum(v, 0x7E)
    norm = sign | v.astype(np.uint32)
    sh = 125 - e.astype(np.int32)
    M = (128 | m).astype(np.int64)
    shc = np.clip(sh, 1, 31)
    vs = M >> shc
    rems = M & ((1 << shc) - 1)
    half = 1 << (shc - 1)
    vs = vs + ((rems > half) | ((rems == half) & ((vs & 1) == 1)))
    sub = np.where(sh > 9, sign, sign | vs.astype(np.uint32))
    out = np.where(ef >= 1, norm, sub)
    out = np.where(e == 0, sign, out)
    out = np.where(e == 0xFF, sign | np.where(m != 0, 0x7F, 0x7E), out)
    return out.astype(np.uint8)


_E4M3_LUT = None


def bf16_to_fp8_bytes(bf16_u8):
    """bf16 rows (raw bytes / uint8 / int16 array, little endian) -> e4m3 bytes with D's conversion (a 65,536-entry table built from bf16_to_e4m3_np)."""
    global _E4M3_LUT
    if _E4M3_LUT is None:
        _E4M3_LUT = bf16_to_e4m3_np(np.arange(65536, dtype=np.uint32))
    if isinstance(bf16_u8, (bytes, bytearray, memoryview)):
        a = np.frombuffer(bytes(bf16_u8), dtype=np.uint16)
    else:
        a = np.ascontiguousarray(np.asarray(bf16_u8)).view(np.uint16).reshape(-1)
    return _E4M3_LUT[a]


class ZcExporter:
    """P_ZC exporter (same call interface as export.Exporter for the worker thread): ``on_layer_ack(layer, cs, ce, pre)`` with ``pre`` = {cfg: bytes} from TtnnReader.finalize
    (cfg 1/3 bf16 latents of layers 2/8/14 and 20, cfg 2/4 row192 keys), the read ranges cut at ceil32(n); entries are kept up to the complete groups of n.
    Emits v2 records: PAGE (fp8 page blocks, streamed), KEYCOL (bf16 slab columns), and at ``window(rings)``: HALO + RING of every layer at n. ``send(frame)`` as Exporter.
    """

    LAT_CFG = {2: 1, 8: 1, 14: 1, 20: 3}
    KEY_CFG = {2: 2, 8: 2, 14: 2, 20: 4}
    RATIO = {2: 2, 8: 2, 14: 2, 20: 1}

    def __init__(
        self,
        rid,
        n,
        ship_from,
        send,
        cols=8,
        ring_rows=128,
        pack_rec=None,
        pack_json=None,
        crc=True,
        geom=None,
        dev_pages=False,
        dev_windows=False,
    ):
        """geom: D's HELLO_ACK "zc" dict (key_cols, ring_rows, page_tokens, sources, ratios, tap_rows, taps, ...): every layout parameter comes from D (B=16 and B=32 entries
        differ); the explicit cols / ring_rows arguments are the fallback when geom lacks them."""
        from . import frames as Fr

        g = dict(geom or {})
        self.geom = g
        self.P = int(g.get("page_tokens", PAGE_TOKENS))
        self.sources = tuple(g.get("sources", SOURCES))
        self.ratios = tuple(g.get("ratios", RATIOS))
        cols, ring_rows = int(g.get("key_cols", cols)), int(g.get("ring_rows", ring_rows))
        assert ship_from % self.P == 0, f"ship_from {ship_from} must be page aligned ({self.P})"
        self.rid, self.n, self.sf, self.send, self.cols, self.ring_rows, self.crc = (
            rid,
            int(n),
            int(ship_from),
            send,
            int(cols),
            int(ring_rows),
            crc,
        )
        self.F = Fr
        self.pages = PageAssembler(self.sf, page_tokens=self.P, sources=self.sources, ratios=self.ratios)
        self.seq = 0
        self.total_frames = self.total_bytes = 0
        self.counts = {"pages": 0, "keyrows": 0, "halo": 0, "ring": 0}
        self.digests = {}
        self.cap = self.n  # (the worker / tests read it)
        self.send_s = 0.0
        self.t_first = None
        self.dev_pages = bool(
            dev_pages
        )  # (P1D S1: the pages went to D's pool on the device: no PAGE records, latents ignored)
        self.dev_windows = bool(dev_windows)  # (P1D S1c: halos + rings go to D on the device: no HALO / RING records)

    def _frame(self, body):
        # REQ_END digest per "cfg:layer:rsv" = crc32 of the record bodies in POSITION order (D's ZcAssembler.digest); P emits pages and each key column's rows ascending
        cfg, layer, rsv = body[0], body[1], int.from_bytes(bytes(body[2:4]), "little")
        k = f"{cfg}:{layer if cfg != CFG_PAGE else 0}:{rsv if cfg == CFG_KEYCOL else 0}"
        self.digests[k] = zlib.crc32(memoryview(body)[SUB.size :], self.digests.get(k, 0))
        fr = self.F.pack_frame(self.F.T_REC, body, self.rid, self.crc)
        import time as _t

        t0 = _t.perf_counter()
        self.send(fr)
        self.send_s += _t.perf_counter() - t0
        self.seq += 1
        self.total_frames += 1
        self.total_bytes += len(body) - SUB.size

    def _emit_pages(self, got):
        if got is None:
            return
        k0, blocks = got
        for r in page_records(k0, blocks, self.seq):
            self._frame(r)
        self.counts["pages"] += blocks.shape[0]

    def on_layer_ack(self, layer, cs, ce, pre=None):
        if self.t_first is None:
            import time as _t

            self.t_first = _t.perf_counter()
        if not pre or layer not in self.RATIO:
            return
        r = self.RATIO[layer]
        e0 = cs // r
        e_end = self.n // r  # complete groups only
        lat = None if self.dev_pages else pre.get(self.LAT_CFG[layer])
        if lat:
            rows = np.frombuffer(bytes(lat), dtype=np.uint8).reshape(-1, 2 * HEAD)  # bf16 rows of 512
            keep = max(0, min(rows.shape[0], e_end - e0))
            fp8 = bf16_to_fp8_bytes(rows[:keep]).reshape(-1, HEAD)
            self._dump(layer, rows[:keep], fp8)
            self.pages.feed(layer, e0, fp8)
            self._emit_pages(self.pages.pop())
        keys = pre.get(self.KEY_CFG[layer])
        if keys:
            kr = np.frombuffer(bytes(keys), dtype=np.uint8).reshape(-1, 192)
            keep = max(0, min(kr.shape[0], e_end - e0))
            per = max(
                1, (MAX_KEYCOL_BYTES) // (2 * KEY_DIM)
            )  # (pf2X 11-30: a column of a long state in ONE record exceeded frames.MAX_PAYLOAD (8 MiB) -> split by rows)
            for c, (row0, arr) in enumerate(key_columns(kr[:keep], self.cols, e0)):
                for a in range(0, arr.shape[0], per):
                    part = arr[a : a + per]
                    self._frame(
                        rec(CFG_KEYCOL, layer, row0 + a, part.shape[0], 2 * KEY_DIM, self.seq, part.tobytes(), rsv=c)
                    )
                    self.counts["keyrows"] += part.shape[0]

    def _dump(self, layer, bf16_rows, fp8_rows):
        """P_ZC_DUMP=dir: the first P_ZC_DUMP_ROWS (default 2048) latent rows of each source of the FIRST zc request, bf16 input and fp8 output, for the byte compare
        against D's write kernel (pfdec runs D's conversion on the same bf16 rows)."""
        import os as _os

        d = _os.environ.get("P_ZC_DUMP")
        if not d or ZcExporter._dumped.get(layer, 0) >= int(_os.environ.get("P_ZC_DUMP_ROWS", "2048")):
            return
        k = min(bf16_rows.shape[0], int(_os.environ.get("P_ZC_DUMP_ROWS", "2048")) - ZcExporter._dumped.get(layer, 0))
        if k <= 0:
            return
        _os.makedirs(d, exist_ok=True)
        i = ZcExporter._dumped.get(layer, 0)
        np.save(_os.path.join(d, f"L{layer}_rows{i}_bf16.npy"), np.ascontiguousarray(bf16_rows[:k]))
        np.save(_os.path.join(d, f"L{layer}_rows{i}_fp8.npy"), np.ascontiguousarray(fp8_rows[:k]))
        ZcExporter._dumped[layer] = i + k

    _dumped = {}

    def window(self, rings):
        """rings: {layer: [128, 512] bf16 tensor/array (ring_host(n) layout, slot p % 128)} of every window layer: HALO (bf16, position order) + RING (fp8, slot order) at n;
        then the last partial page."""
        if not self.dev_pages:
            self._emit_pages(self.pages.flush(self.n))
        if self.dev_windows:
            return
        for L, ring in sorted(rings.items()):
            bits = (
                np.asarray(
                    ring.contiguous().view(__import__("torch").int16).numpy() if hasattr(ring, "contiguous") else ring
                )
                .reshape(WIN, HEAD)
                .astype(np.int16)
            )
            h = halo_at(bits, self.n)
            self._frame(rec(CFG_HALO, L, self.n, WIN, 2 * HEAD, self.seq, h.tobytes()))
            slots = ring_slots(bits, self.n, self.ring_rows)
            self._frame(rec(CFG_RING, L, self.n, self.ring_rows, HEAD, self.seq, bf16_to_fp8_bytes(slots).tobytes()))
            self.counts["halo"] += 1
            self.counts["ring"] += 1

    def s3(self, res):
        """S3 state captured on P's last chunk (zc_s3.S3Capture.take(), or the resident copy for a 'same' request): TAPS / HEADIN / PREVCS records (P_ZC_S3=1)."""
        from . import zc_s3 as S

        if not res:
            return
        tap_layers = tuple(
            self.geom.get("tap_layers", self.geom.get("taps", S.TAP_LAYERS))
        )  # (D's HELLO_ACK: tap_layers, tap_rows_per_pos = 10 rows of 512 per position; the window is 128 positions)
        taps = (
            S.taps_slots(res["taps"], self.n, tap_layers=tap_layers, tap_rows=S.TAP_ROWS)
            if len(res.get("taps", {})) == len(tap_layers)
            else None
        )
        hb = S.headin_bytes(*res["headin"]) if "headin" in res else None
        recs = (
            S.s3_records(self.n, taps, hb, res.get("prevcs", {}), self.seq, tap_layers=tap_layers)
            if taps is not None
            else []
        )
        for r in recs:
            self._frame(r)
        self.counts["s3"] = len(recs)

    def halo_m(self, rings, m):
        """no-tail + P_ZC_HALO_M: {layer: ring_host(m)} of every window layer -> HALOM records (halo at m, bf16, position order) for D's import of [0, m)"""
        for L, ring in sorted(rings.items()):
            bits = (
                np.asarray(
                    ring.contiguous().view(__import__("torch").int16).numpy() if hasattr(ring, "contiguous") else ring
                )
                .reshape(WIN, HEAD)
                .astype(np.int16)
            )
            self._frame(rec(CFG_HALOM, L, int(m), WIN, 2 * HEAD, self.seq, halo_at(bits, int(m)).tobytes()))
            self.counts["halo_m"] = self.counts.get("halo_m", 0) + 1
        self.m = int(m)

    def end_payload(self, timing=None):
        return {
            "request_id": self.rid,
            "cap": self.n,
            **({"halo_m": self.m} if getattr(self, "m", None) else {}),
            "ship_from": self.sf,
            "zc": 1,
            "digest": {k: f"{v & 0xFFFFFFFF:08x}" for k, v in sorted(self.digests.items())},
            "zc_counts": dict(self.counts),
            "total_frames": self.total_frames,
            "total_bytes": self.total_bytes,
            "timing": timing or {},
        }


class ZcCheck:
    """Reference completeness check of one P_ZC request (the fake D / RefReceiver; D's real one is pf2X's ZcAssembler): pages [ship_from/128, ceil(n/128)), key rows of the complete
    groups per owner layer and column, HALO + RING of every window layer; duplicates rejected."""

    OWNERS = {2: 2, 8: 2, 14: 2, 20: 1}

    def __init__(self, n, ship_from=0, cols=8, ring_rows=128, layers=range(40), geom=None):
        g = dict(geom or {})
        cols, ring_rows = int(g.get("key_cols", cols)), int(g.get("ring_rows", ring_rows))
        self.P = int(g.get("page_tokens", PAGE_TOKENS))
        self.OWNERS = {s: r for s, r in zip(g.get("sources", SOURCES), g.get("ratios", RATIOS))}
        self.n, self.sf, self.cols, self.rr, self.layers = (
            int(n),
            int(ship_from),
            int(cols),
            int(ring_rows),
            tuple(layers),
        )
        self.k0, self.k1 = self.sf // self.P, -(-self.n // self.P)
        self.pages, self.keys, self.halo, self.ring = set(), {}, set(), set()
        self.bytes = 0

    def add(self, payload):
        r = unrec(payload)
        cfg, L, pos, n = r["cfg"], r["layer"], r["pos"], r["n"]
        self.bytes += len(r["body"])
        if cfg == CFG_PAGE:
            for k in range(pos, pos + n):
                if k in self.pages or not self.k0 <= k < self.k1:
                    raise ValueError(f"page {k}")
                self.pages.add(k)
        elif cfg == CFG_KEYCOL:
            d = self.keys.setdefault((L, r["rsv"]), set())
            for q in range(pos, pos + n):
                if q in d:
                    raise ValueError(f"key row {L}/{r['rsv']}/{q}")
                d.add(q)
        elif cfg == CFG_HALO:
            if pos != self.n or L in self.halo:
                raise ValueError(f"halo {L} at {pos}")
            self.halo.add(L)
        elif cfg == CFG_RING:
            if pos != self.n or n != self.rr or L in self.ring:
                raise ValueError(f"ring {L} at {pos} rows {n}")
            self.ring.add(L)
        elif cfg == CFG_HALOM:  # (no-tail halo at m for D's import; optional, announced in REQ_END "halo_m")
            self.halom = getattr(self, "halom", set())
            if L in self.halom or pos % 512 or not 0 < pos < self.n:
                raise ValueError(f"halo_m {L} at {pos}")
            self.halom.add(L)
        elif cfg in (9, 10, 11):  # S3: TAPS / HEADIN / PREVCS (optional, P_ZC_S3)
            self.s3 = getattr(self, "s3", set())
            if (cfg, L) in self.s3:
                raise ValueError(f"duplicate s3 cfg {cfg} layer {L}")
            self.s3.add((cfg, L))
        else:
            raise ValueError(f"cfg {cfg}")

    def missing(self):
        out = []
        if self.pages != set(range(self.k0, self.k1)):
            out.append(f"pages {len(self.pages)} of {self.k1 - self.k0}")
        for L, r in self.OWNERS.items():
            for c in range(self.cols):
                want = set(e // self.cols for e in range(self.sf // r, self.n // r) if e % self.cols == c)
                if self.keys.get((L, c), set()) != want:
                    out.append(f"keys L{L} c{c}")
        for L in self.layers:
            if L not in self.halo:
                out.append(f"halo L{L}")
            if L not in self.ring:
                out.append(f"ring L{L}")
        return out
