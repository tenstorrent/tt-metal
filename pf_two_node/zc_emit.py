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

import numpy as np

PAGE_TOKENS = 128
SOURCES = (2, 8, 14, 20)
RATIOS = (2, 2, 2, 1)
HEAD = 512
KEY_DIM = 128
WIN = 128
CFG_PAGE, CFG_KEYCOL, CFG_HALO, CFG_RING = 5, 6, 7, 8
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
        n_ent = min(n_tokens // r - e0, a.shape[0])  # complete groups only (the partial group is D's lat_buf, shipped separately)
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


def scatter_reference(pool, page_table_row, lat, n_tokens, first_token=0, page_tokens=PAGE_TOKENS, ratios=RATIOS, sources=SOURCES):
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


def _e4m3_to_f32(u8):
    """OCP float8_e4m3fn decode (no inf; 0x7f/0xff = NaN)."""
    u = np.asarray(u8, dtype=np.uint8).astype(np.int32)
    s = np.where(u & 0x80, -1.0, 1.0).astype(np.float32)
    e = (u >> 3) & 0xF
    m = (u & 0x7).astype(np.float32)
    val = np.where(e == 0, m / 8.0 * 2.0**-6, (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0)).astype(np.float32)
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
    """P's row192 records of entries [row0_entry, row0_entry + n) -> [cols] of (first slab row, uint16 bf16 bits [rows, 128]): D's keys_to_slab_cols(unpack_row192(.))
    layout. A delta must start at a multiple of cols entries (ship_from / ratio % cols == 0)."""
    assert row0_entry % cols == 0, f"delta key entry {row0_entry} is not a multiple of {cols} columns"
    k = f32_to_bf16_bits(unpack_row192_np(row192_u8))
    n = k.shape[0]
    assert n % cols == 0, f"{n} key entries are not a multiple of {cols} columns"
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
            raise ValueError(f"source {src}: rows start at entry {entry0}, expected {self.e_next[src]} (rows must arrive in order, without gaps)")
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
