# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P's vision layer (P_VIS=1, default off; pone PLAN section J): image prompts prefilled on P with rel7's semantics.

rel7 (models/demos/blackhole/deepseek_v41_flash) computes the image rows with its tower and keeps them per user in a
VisionBook (tt/vision_state.py). For a P chunk [start, start + n) the caller hands P a ``VisChunk``: the image mask of
the chunk's natural positions and the encoder rows of the masked positions, in order (``VisChunk.from_seq`` slices the
user's VisionSeq exactly as ``VisionSeq.window`` does, without building the [n, dim] window). P then applies, per chunk:

  * embedding override: x = emb * keep + override (keep 0 / 1: exact) on the embedding's own layout, chip (r, c) =
    natural rows [r W, (r + 1) W) of the chunk (W = n / SP) and hidden columns c. Only the image rows go up, as a
    per-chip table [Kb, H/TP] (row 0 zero; Kb a bucket) plus an index map [W] (0 = keep the embedding, k = table row
    k) and keep [W, 1]: ov = embedding(index, table) on the device, three ops a chunk with images, none without;
  * bias_vl routing (checkpoint Gate: rank = score + where(image, bias_vl, bias)):
      - MOE_IMPL=block, MOE_HEAD=fused (the served P): the fused head reads its router bias once a call
        (router_input_feeder.cpp). Each layer's ``head_w.router_bias`` becomes an EXTENDED tensor (control tile + the
        text bias + bias_vl, 1 + 2 T pages, kernels/vis_bias_vl.hpp) and one SELECTOR tensor (a 4 KB page a chip: per
        row tile of its SP row (kind, lane mask)) is rewritten per chunk with images (and once after: the text chunk
        that follows). The feeder of row tile g then holds where(lane image, bias_vl, bias) per lane;
      - MOE_IMPL=flat (tt/router.py): the full-shape bias rows of the fused gate are bias + vl * (bias_vl - bias)
        (rel7's DSV41Gate formula), vl [W, 1] per chunk;
  * Engram: image positions are DEAD (no n-gram spans an image; the tails carry DEAD across chunks) and their Engram
    rows are zero (the checkpoint's masked gate: value = wkv(0) = 0). One extra entry of the hasher's token map maps
    the SENTINEL id to DEAD; the host ids of image positions become the sentinel (csrc/engram_host.cpp writes row -1 =
    a zero row for a position whose own compressed id is DEAD; never true for a vocabulary id).

Host packers and the kernel's page / word math are pure torch / numpy (tests/test_vision_p_cpu.py); ``VisionP`` is the
device side. Install: ``VisionP.install(runtime, chunk_sizes)`` after ``adapter.build_runtime`` and BEFORE
``runtime.compile`` and before rel7's first trace capture (every persistent tensor is allocated there); the chunk's
VisChunk goes in as ``runtime.prefill_chunk(..., vis=VisChunk)``.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

LANES = 32
TILE_WORDS = 1024
# the extended router bias (kernels/vis_bias_vl.hpp: the same constants)
MARKER0, MARKER1 = 0x56495331, 0x4C425631
SELECTOR_ADDRESS_WORD = 2
TILES_WORD = 3
LANDING_WORD = 16
VL_WORD = 256
KIND_TEXT, KIND_IMAGE, KIND_MIXED = 0, 1, 2
# the override table's row buckets (a table holds Kb rows a chip, row 0 zero); the last bucket is W + 32 (a whole SP row).
# KEEP_ROWS: the keep table [32, dim/TP] a chip, row 0 ones (text), row 1 zeros (image): keep = embedding(idx2, KEEP) - a
# [W] index instead of a [W, 1] TILE upload (32x padding)
OV_BUCKETS = (128, 256, 512)
MAX_WAVES = 4  # (the device path: tower waves one chunk may draw from; more -> the host path)


def on() -> bool:
    return os.environ.get("P_VIS", "0") == "1"


# the image token types (models/demos/blackhole/deepseek_v41_flash/tt/image_processor.py: TEXT -1, IMAGE_START, IMAGE,
# IMAGE_NEW_LINE, IMAGE_END = 0 .. 3) and the device path's delimiter rows: row 0 of every wave table is zero, rows 1 .. 3
# the learned start / end / newline vectors, then the wave's aligner rows (VisionP.wave_sink)
T_START, T_IMAGE, T_NEWLINE, T_END = 0, 1, 2, 3
DELIM_START, DELIM_END, DELIM_NEWLINE = -1, -2, -3
DELIM_ROW = {DELIM_START: 1, DELIM_END: 2, DELIM_NEWLINE: 3}
WAVE_HEAD = 4  # (rows before a wave's aligner rows)


# ------------------------------------------------------------------------------------------------ tile word layout
def tile_word(row: int, col: int) -> int:
    """word of element (row, col) of a 32 x 32 tile of 32-bit values: four 16 x 16 faces, row-major (vis_bias_vl.hpp)"""
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15)


_W2RC = None


def _w2rc():
    global _W2RC
    if _W2RC is None:
        rows = np.empty(TILE_WORDS, dtype=np.int64)
        cols = np.empty(TILE_WORDS, dtype=np.int64)
        for r in range(32):
            for c in range(32):
                w = tile_word(r, c)
                rows[w], cols[w] = r, c
        _W2RC = (rows, cols)
    return _W2RC


def logical_from_words(words) -> np.ndarray:
    """the raw words of one tile page [1024] -> the logical [32, 32] matrix whose TILE layout has those words"""
    words = np.asarray(words).reshape(-1)
    assert words.size == TILE_WORDS, words.size
    rows, cols = _w2rc()
    out = np.zeros((32, 32), dtype=words.dtype)
    out[rows, cols] = words
    return out


def words_from_logical(t) -> np.ndarray:
    """a logical [32, 32] tile -> its page words (TILE layout)"""
    t = np.asarray(t)
    rows, cols = _w2rc()
    return t[rows, cols]


# ------------------------------------------------------------------------------------------------ the chunk's images
class VisChunk:
    """The images of one P chunk: ``start`` (absolute position of the chunk's row 0), ``n`` (rows, the chunk size),
    ``mask`` bool [n] (natural positions start .. start + n - 1 inside an image span), ``rows`` bf16 [k, dim]: the
    encoder rows of the masked positions in position order (k = mask.sum(); a masked position without encoder rows -
    an image inside a prefix hit, never computed - holds zeros, exactly as VisionSeq.window)."""

    def __init__(self, start: int, n: int, mask, rows, dkeys=None, drel=None):
        """``dkeys`` / ``drel`` (optional, one per masked row, ``from_seq``): the unsalted content key of the row's image
        (None: unknown) and the row within the tower's output: k >= 0 = aligner row k, DELIM_START / DELIM_END /
        DELIM_NEWLINE = the learned vectors (VisionP's device path, ``wave_sink``)."""
        self.start, self.n = int(start), int(n)
        self.mask = torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
        assert self.mask.numel() == self.n, (self.mask.numel(), self.n)
        self.rows = rows
        self.dkeys, self.drel = dkeys, drel
        k = int(self.mask.sum())
        assert (k == 0 and (rows is None or rows.shape[0] == 0)) or rows.shape[0] == k, (
            k,
            None if rows is None else rows.shape,
        )

    @property
    def any(self) -> bool:
        return bool(self.mask.any())

    @classmethod
    def from_window(cls, start: int, mask, emb):
        """from ``VisionSeq.window(start, n)``'s (mask [n], emb [n, dim])"""
        m = torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
        return cls(start, m.numel(), m, emb[m].contiguous())

    @classmethod
    def from_seq(cls, seq, start: int, n: int):
        """``VisionSeq.window(start, n)`` restricted to the masked rows: the same mask, the same rows (bit-equal), no
        [n, dim] window. ``seq`` None: a text chunk."""
        if seq is None:
            return cls(start, n, torch.zeros(n, dtype=torch.bool), None)
        L = seq.types.numel()
        m = torch.zeros(n, dtype=torch.bool)
        k = max(0, min(n, L - start))
        if k:
            m[:k] = seq.types[start : start + k] >= 0
        cnt = int(m.sum())
        if cnt == 0:
            return cls(start, n, m, torch.zeros(0, seq.dim, dtype=torch.bfloat16))
        rows = torch.zeros(cnt, seq.dim, dtype=torch.bfloat16)
        rank = torch.cumsum(m.to(torch.int64), 0) - 1  # (row in ``rows`` of each masked position)
        ck = getattr(seq, "ckeys", None)
        dkeys = [None] * cnt if ck is not None else None
        drel = torch.zeros(cnt, dtype=torch.int64) if ck is not None else None
        for j, (s, r) in enumerate(seq.spans):
            lo, hi = max(s, start), min(s + r.shape[0], start + n)
            if lo < hi:
                sel = m[lo - start : hi - start]
                dst = rank[lo - start : hi - start][sel]
                rows[dst] = r[lo - s : hi - s][sel].to(torch.bfloat16)
                if ck is not None and ck[j] is not None:
                    t = seq.types[s : s + r.shape[0]]
                    rel = torch.where(
                        t == T_IMAGE,
                        torch.cumsum((t == T_IMAGE).to(torch.int64), 0) - 1,
                        torch.where(t == T_START, DELIM_START, torch.where(t == T_END, DELIM_END, DELIM_NEWLINE)),
                    )
                    drel[dst] = rel[lo - s : hi - s][sel]
                    for d in dst.tolist():
                        dkeys[d] = ck[j]
        return cls(start, n, m, rows, dkeys, drel)


# ------------------------------------------------------------------------------------------------ bias_vl: fused head
def selector_words(mask, sp: int, W: int) -> np.ndarray:
    """the chunk's image mask (natural positions, [sp * W]) -> int32 [sp, 1024]: per SP row r, words [2 g], [2 g + 1]
    = (kind, lane mask) of row tile g (rows 32 g .. 32 g + 31 of the SP row)"""
    m = np.asarray(mask, dtype=bool).reshape(sp, W)
    R = W // LANES
    assert R * LANES == W and 2 * R <= TILE_WORDS, (W, R)
    bits = m.reshape(sp, R, LANES).astype(np.uint64) << np.arange(LANES, dtype=np.uint64)
    lanes = bits.sum(axis=-1).astype(np.uint64)  # [sp, R]
    full = np.uint64(0xFFFFFFFF)
    kind = np.where(lanes == 0, KIND_TEXT, np.where(lanes == full, KIND_IMAGE, KIND_MIXED)).astype(np.int64)
    out = np.zeros((sp, TILE_WORDS), dtype=np.uint32)
    out[:, 0 : 2 * R : 2] = kind.astype(np.uint32)
    out[:, 1 : 2 * R : 2] = lanes.astype(np.uint32)
    return out.view(np.int32)


def selector_pages(mask, sp: int, W: int) -> np.ndarray:
    """int32 [sp, 32, 32]: each SP row's selector page as the logical tile ttnn tilizes into those words"""
    w = selector_words(mask, sp, W)
    return np.stack([logical_from_words(w[r]) for r in range(sp)])


def _f32_bits(x: torch.Tensor) -> np.ndarray:
    return x.detach().to(torch.float32).contiguous().view(torch.int32).numpy()


def ext_bias_rows(bias: torch.Tensor, bias_vl: torch.Tensor, selector_address: int) -> np.ndarray:
    """bias / bias_vl fp32 [E] (the head's expert order) -> int32 [32 + 2 E, 32]: the extended router bias as a
    logical TILE matrix (vis_bias_vl.hpp): page 0 the control tile, pages 1 .. T the text bias, T+1 .. 2T bias_vl"""
    E = int(bias.numel())
    assert E % LANES == 0 and E + VL_WORD <= TILE_WORDS and int(bias_vl.numel()) == E, (E, bias_vl.shape)
    T = E // LANES
    ctrl = np.zeros(TILE_WORDS, dtype=np.uint32)
    ctrl[0], ctrl[1] = MARKER0, MARKER1
    ctrl[SELECTOR_ADDRESS_WORD] = int(selector_address) & 0xFFFFFFFF
    ctrl[TILES_WORD] = T
    ctrl[VL_WORD : VL_WORD + E] = _f32_bits(bias_vl).view(np.uint32)
    ctrl32 = ctrl.view(np.int32)
    out = np.empty((32 + 2 * E, LANES), dtype=np.int32)
    out[:32] = logical_from_words(ctrl32)
    out[32 : 32 + E] = np.repeat(_f32_bits(bias).reshape(E, 1), LANES, axis=1)
    out[32 + E :] = np.repeat(_f32_bits(bias_vl).reshape(E, 1), LANES, axis=1)
    return out


def emulate_feeder(stock_or_ext_rows: np.ndarray, selector_page_logical, row_tile: int, tiles: int) -> np.ndarray:
    """What router_input_feeder.cpp leaves in cb_bias (as fp32 [32 tiles, 32] logical, rows = experts): the stock
    read of pages 0 .. tiles - 1 then vis_bias_vl::select, word by word on the page layout (the CPU twin of the
    kernel). ``stock_or_ext_rows``: int32 logical [rows, 32] of the router bias tensor; ``selector_page_logical``:
    int32 [32, 32] of the chip's selector page (None for a stock bias)."""
    t = np.asarray(stock_or_ext_rows, dtype=np.int32)
    pages = [words_from_logical(t[32 * p : 32 * p + 32]) for p in range(t.shape[0] // 32)]
    cb = [pages[p].copy() for p in range(tiles)]  # (the stock read)
    ctrl = cb[0]
    u = ctrl.view(np.uint32)
    if not (int(u[0]) == MARKER0 and int(u[1]) == MARKER1):
        return _cb_rows(cb)
    sel = words_from_logical(np.asarray(selector_page_logical, dtype=np.int32))
    byte = 8 * row_tile
    ctrl[LANDING_WORD : LANDING_WORD + 16] = sel[(byte & ~63) // 4 : (byte & ~63) // 4 + 16]  # (the 64 B read)
    at = LANDING_WORD + ((2 * row_tile) & 15)
    kind, lanes = int(u[at]), int(u[at + 1])
    if kind == KIND_IMAGE:
        return _cb_rows([pages[1 + tiles + i].copy() for i in range(tiles)])
    mixed = kind == KIND_MIXED and lanes != 0
    vl_head = ctrl[VL_WORD : VL_WORD + 32].copy() if mixed else None
    for i in range(1, tiles):
        cb[i] = pages[1 + i].copy()
    if mixed:
        for i in range(1, tiles):
            _patch(cb[i], ctrl[VL_WORD + 32 * i : VL_WORD + 32 * i + 32], lanes)
    cb[0] = pages[1].copy()
    if mixed:
        _patch(cb[0], vl_head, lanes)
    return _cb_rows(cb)


def _patch(tile_words, values, lanes):
    for row in range(32):
        for j in range(32):
            if lanes >> j & 1:
                tile_words[tile_word(row, j)] = values[row]


def _cb_rows(cb) -> np.ndarray:
    return np.concatenate([logical_from_words(w) for w in cb]).view(np.float32)


def lane_bias_reference(bias, bias_vl, lane_mask) -> np.ndarray:
    """the checkpoint's rule for 32 token lanes: fp32 [E, 32] = where(lane image, bias_vl, bias)"""
    m = np.asarray(lane_mask, dtype=bool).reshape(1, LANES)
    b = bias.detach().float().numpy().reshape(-1, 1)
    v = bias_vl.detach().float().numpy().reshape(-1, 1)
    return np.where(m, v, b).astype(np.float32)


# ------------------------------------------------------------------------------------------------ bias_vl: flat router
def vl_rows(mask, sp: int, W: int) -> torch.Tensor:
    """fp32 [sp, 1, W, 1]: 1 at the image rows of each SP row (tt/router.py's per-token bias, rel7's ``vl``)"""
    return torch.as_tensor(mask, dtype=torch.bool).reshape(sp, 1, W, 1).float()


# ------------------------------------------------------------------------------------------------ embedding override
def ov_bucket(k_rows: int, W: int) -> int:
    """the table rows for a chunk whose busiest SP row has ``k_rows`` image rows (row 0 is the zero row)"""
    for b in OV_BUCKETS:
        if k_rows + 1 <= b and b < W + 32:
            return b
    return W + 32


def ov_buckets(W: int) -> list:
    return sorted({b for b in OV_BUCKETS if b < W + 32} | {W + 32})


def pack_override(vc: VisChunk, sp: int):
    """-> (index int32 [sp, W] (0 = the zero row, k >= 1 = table row k), index2 int32 [sp, W] (0 text -> keep row of
    ones, 1 image -> the zero keep row), table bf16 [sp, Kb, dim] (row 0 zero), Kb): each SP row's own image rows in
    order"""
    n = vc.n
    W = n // sp
    assert W * sp == n, (n, sp)
    m = vc.mask.reshape(sp, W)
    cnt = m.sum(dim=1)
    Kb = ov_bucket(int(cnt.max()), W)
    dim = vc.rows.shape[1]
    idx = torch.zeros(sp, W, dtype=torch.int32)
    table = torch.zeros(sp, Kb, dim, dtype=torch.bfloat16)
    off = 0
    for r in range(sp):
        k = int(cnt[r])
        if k == 0:
            continue
        pos = m[r].nonzero().reshape(-1)
        idx[r, pos] = torch.arange(1, k + 1, dtype=torch.int32)
        table[r, 1 : 1 + k] = vc.rows[off : off + k]
        off += k
    assert off == vc.rows.shape[0], (off, vc.rows.shape)
    return idx, m.to(torch.int32), table, Kb


def keep_table(dim_tp: int) -> torch.Tensor:
    """bf16 [32, dim_tp]: row 0 ones (a text row keeps its embedding), row 1 and the rest zeros"""
    t = torch.zeros(32, dim_tp, dtype=torch.bfloat16)
    t[0] = 1
    return t


def emulate_override(emb, idx, idx2, table) -> torch.Tensor:
    """the device ops on each chip, gathered back: emb bf16 [sp * W, dim] (the chunk's embedding rows, natural order)
    -> emb * KEEP[idx2] + table[idx] (bf16 arithmetic as the device: exact for keep 0 / 1)"""
    sp, W = idx.shape
    e = emb.reshape(sp, W, -1).to(torch.bfloat16)
    keep = keep_table(e.shape[-1])[idx2.long()]
    ov = torch.stack([table[r][idx[r].long()] for r in range(sp)])
    return (e * keep + ov).reshape(sp * W, -1)


def pack_wave_index(vc: VisChunk, sp: int, rows_of: dict):
    """The device path (the tower's output still on the mesh): ``rows_of`` {content key: (wave id, base row)} (VisionP.
    wave_sink) -> ({wave id: index int32 [sp, W]: the wave table row of each image position of that wave's images, 0
    elsewhere}, index2 int32 [sp, W] (1 at image positions)), or None when a masked row's image is not on the device (the
    host path then uploads it). Delimiter rows (start / end / newline) are rows 1 .. 3 of every wave table (= -drel).
    Vectorised: one Python step per distinct image, not per row."""
    if not vc.any or vc.dkeys is None:
        return None
    uniq = list(dict.fromkeys(vc.dkeys))
    if any(k is None or k not in rows_of for k in uniq):
        return None
    W = vc.n // sp
    pos = vc.mask.nonzero().reshape(-1)
    at = {k: i for i, k in enumerate(uniq)}
    kid = torch.tensor([at[k] for k in vc.dkeys], dtype=torch.int64)
    wid = torch.tensor([rows_of[k][0] for k in uniq], dtype=torch.int64)[kid]
    base = torch.tensor([rows_of[k][1] for k in uniq], dtype=torch.int64)[kid]
    rel = vc.drel.to(torch.int64)
    row = torch.where(rel >= 0, base + rel, -rel).to(torch.int32)  # (DELIM_ROW[r] == -r for r = -1, -2, -3)
    idx = {}
    for w in torch.unique(wid).tolist():
        sel = wid == w
        t = torch.zeros(sp * W, dtype=torch.int32)
        t[pos[sel]] = row[sel]
        idx[int(w)] = t.reshape(sp, W)
    return idx, vc.mask.to(torch.int32).reshape(sp, W)


def fuse_index(idx2, idxs: dict, max_waves: int):
    """-> int32 [sp, (1 + max_waves) W]: index2 then each wave's index (in ``idxs`` order), zeros after: ONE upload of
    the device path's index maps (sliced on the device)"""
    sp, W = idx2.shape
    out = torch.zeros(sp, (1 + max_waves) * W, dtype=torch.int32)
    out[:, :W] = idx2
    for k, t in enumerate(idxs.values()):
        out[:, (1 + k) * W : (2 + k) * W] = t
    return out


def wave_table(delim3, aligner_rows, nt_pad):
    """bf16 [WAVE_HEAD + len(aligner_rows) * nt_pad, dim]: what VisionP.wave_sink builds on every chip (all columns
    together): a zero row, the start / end / newline vectors, then each image of the wave at its own nt_pad rows (the
    aligner rows, then padding)"""
    dim = delim3.shape[-1]
    t = torch.zeros(WAVE_HEAD + len(aligner_rows) * nt_pad, dim, dtype=torch.bfloat16)
    t[1:4] = delim3
    for i, r in enumerate(aligner_rows):
        t[WAVE_HEAD + i * nt_pad : WAVE_HEAD + i * nt_pad + r.shape[0]] = r
    return t


def emulate_wave_override(emb, idxs: dict, idx2, tables: dict) -> torch.Tensor:
    """the device path's ops, gathered back: emb * KEEP[idx2] + sum over waves of table_w[idx_w]"""
    sp, W = idx2.shape
    e = emb.reshape(sp, W, -1).to(torch.bfloat16)
    out = e * keep_table(e.shape[-1])[idx2.long()]
    for w, i in idxs.items():
        out = out + tables[w][i.long()]
    return out.reshape(sp * W, -1)


# ------------------------------------------------------------------------------------------------ Engram
def enable_engram_sentinel(engram_rows_by_layer) -> int | None:
    """Extend every engram layer's hasher token map by one DEAD entry (once per hasher) -> the sentinel id (the old map
    size; None without engram layers). Before the first chunk (the C++ constants are cached per hasher: cleared)."""
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD

    sentinel, seen = None, set()
    for rows in engram_rows_by_layer.values():
        h = rows.hasher
        if id(h) not in seen:
            seen.add(id(h))
            if getattr(h, "_vis_sentinel", None) is None:
                tm = h.token_map
                h._vis_sentinel = int(tm.shape[0])
                h.token_map = torch.cat([tm, torch.tensor([DEAD], dtype=tm.dtype)])
            assert sentinel is None or sentinel == h._vis_sentinel, "engram layers with different token maps"
            sentinel = h._vis_sentinel
        rows.vocab = int(h.token_map.shape[0])
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as EH

        EH._HASH_ARGS.clear()
    except Exception:  # noqa: BLE001 (no C++ path in this process)
        pass
    return sentinel


def engram_table_ok(table: str, rows: str) -> bool:
    """P_VIS: the Engram tables whose host job writes a zero row for an image position (row -1): the resident bfp8 table and
    ENGRAM_TABLE=shared (pone Engram sharing: rel7's raw table, the one-call raw job or the split gather; bfp8 rows)."""
    return table in ("resident", "shared") and rows == "bfp8"


def engram_ids(ids, mask, sentinel: int, valid: int | None = None):
    """the chunk's natural-order host ids [n] (PAD past the end) -> a copy with ``sentinel`` at the image positions
    below ``valid`` (the pad stays pad)"""
    out = torch.as_tensor(ids).reshape(-1).clone()
    m = torch.as_tensor(mask, dtype=torch.bool).reshape(-1)[: out.numel()].clone()
    if valid is not None:
        m[int(valid) :] = False
    out[m] = int(sentinel)
    return out


# ------------------------------------------------------------------------------------------------ device side
ACTIVE = None  # the process's VisionP (tt/router.py reads ``router_vl`` through it)


def router_vl(rows: int):
    """MOE_IMPL=flat: the current chunk's vl [1, 1, rows, 1] fp32 per chip, or None (no image in the chunk)"""
    v = ACTIVE
    return None if v is None else v.vl_for(rows)


class VisionP:
    """P_VIS=1 on one P runtime (DS41PrefillRuntime): the persistent buffers, the per-chunk uploads and the hooks."""

    def __init__(self, runtime, chunk_sizes=None, log=print):
        import ttnn

        from .settings import settings

        self.ttnn, self.log = ttnn, log
        self.runtime = runtime
        self.model = runtime.model
        self.mesh = self.model.mesh
        self.sp, self.tp = (int(x) for x in tuple(self.mesh.shape))
        self.dim = int(self.model.cfg.dim)
        sizes = sorted({int(c) for c in (chunk_sizes or [self.model.chunk])})
        assert all(c % (self.sp * LANES) == 0 for c in sizes), sizes
        self.sizes = sizes
        self.impl = settings.get("MOE_IMPL")
        self.head = self.impl == "block"
        if self.head:
            assert (
                settings.get("MOE_HEAD") == "fused" and settings.get("MOE_BLOCK_SRC") == "block"
            ), "P_VIS bias_vl: MOE_IMPL=block needs MOE_HEAD=fused, MOE_BLOCK_SRC=block (the moe_head feeder)"
        if self.model.engram:
            assert (
                settings.get("ENGRAM_DEVICE") == "off"
            ), "P_VIS: the Engram DEAD positions are host-side (ENGRAM_DEVICE=off)"
            assert (
                settings.get("ENGRAM_HOST_IMPL") == "cpp"
            ), "P_VIS: image rows are zeroed by the C++ hash (ENGRAM_HOST_IMPL=cpp)"
            # (row -1 -> a zero row in the C++ hash + the bfp8 tiling: the resident table's (tile_block) or, pone Engram
            # sharing, rel7's raw table's (fill_job_raw's raw_tile_block; the split path's gather zeroes it too), with
            # ENGRAM_ASYNC + HOST_HIDE. The reference-hash paths would hash an image position instead.)
            assert engram_table_ok(
                settings.get("ENGRAM_TABLE"), settings.get("ENGRAM_ROWS")
            ), "P_VIS: the Engram zero rows need a bfp8 table P tiles itself (ENGRAM_TABLE=resident or shared, ENGRAM_ROWS=bfp8)"
            assert getattr(
                self.model, "_host_hide", False
            ), "P_VIS: Engram jobs must hash in C++ (ENGRAM_ASYNC=on, HOST_HIDE on)"
        self.sentinel = enable_engram_sentinel(self.model.engram) if self.model.engram else None
        self.cur = None  # (W, Kb) of the chunk running with images
        self._cur_mask = None
        self._sel_dirty = False
        self._ext = {}  # layer -> extended router bias (persistent)
        self._seen = set()
        self.t_upload = 0.0  # main-thread seconds of the last begin (selector + waiting for the override upload job)
        self.t_job = 0.0  # worker seconds of the last override upload job (pack + host tensors + enqueued copies)
        # the override upload: a worker thread packs the chunk's image rows and writes them on CQ ``cq_up`` (default 1 when
        # the mesh has 2 command queues; P_VIS_UPLOAD_CQ=0: CQ0, the copies still off the main thread). Events order it:
        # CQ up waits for ``_free_ev`` (CQ0, after the last override read the buffers); CQ0 waits for the job's ready
        # event before the override reads them. ``prefetch(vc)`` starts it early (overlapped with the previous chunk).
        self.cq_up = self._upload_cq()
        self._free_ev = None
        self._job = None  # (VisChunk, Future -> (W, Kb, ready event))
        self._deferred = None  # a prefetch asked for while the current image chunk's override is not enqueued yet
        self._ov_pending = False
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(1, thread_name_prefix="pvis-upload")
        # the device path (attach_tower): the tower's waves of this step on every chip, {wave id: table}, {key: (wave id, base)}
        self.delim4 = None
        self._waves, self._rows_of, self._wid = {}, {}, 0
        self._rows_ver = 0  # (bumped whenever _rows_of changes: the per-chunk pack cache)
        self._slots, self._slot_keys, self.slot_rows, self.nt_max = [], [], 0, 0
        self.stats = {"wave_slot_used": 0, "wave_fallback": 0, "chunk_device_path": 0, "chunk_host_path": 0}
        self.al_buckets = ()
        self.path = None  # "device" / "host" / None: the last image chunk's override source
        self._alloc()

    # ---- persistent buffers (before rel7's first capture)
    def _rep(self, t, dtype, layout):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _host(self, t, dtype, layout, dims):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=dims),
        )

    def _dev(self, t, dtype, layout, dims):
        ttnn = self.ttnn
        return ttnn.to_device(self._host(t, dtype, layout, dims), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _alloc(self):
        ttnn = self.ttnn
        t0 = time.perf_counter()
        if self.head:  # the selector: a page a chip, its SP row's words (all text)
            self.sel = self._dev(
                torch.zeros(self.sp, 1, 32, 32, dtype=torch.int32), ttnn.int32, ttnn.TILE_LAYOUT, (0, None)
            )
            self.sel_address = int(self.sel.buffer_address())
        self.ov = {}
        self.dov = {}
        self.vl = {}
        self.keept = self._rep(keep_table(self.dim // self.tp), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        for c in self.sizes:
            W = c // self.sp
            idx = self._dev(torch.zeros(self.sp, W, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None))
            idx2 = self._dev(torch.zeros(self.sp, W, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None))
            tables = {
                kb: self._dev(
                    torch.zeros(self.sp * kb, self.dim, dtype=torch.bfloat16),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    (0, 1),
                )
                for kb in ov_buckets(W)
            }
            self.ov[W] = (idx, idx2, tables)
            # (the device path's own index buffer, ONE upload: keep index then one index a wave, sliced on the device; a
            # host-path upload on CQ 1 may be writing self.ov meanwhile)
            self.dov[W] = self._dev(
                torch.zeros(self.sp, (1 + MAX_WAVES) * W, dtype=torch.int32),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                (0, None),
            )
            if not self.head:
                self.vl[W] = self._dev(torch.zeros(self.sp, 1, W, 1), ttnn.float32, ttnn.TILE_LAYOUT, (0, None))
        self.log(
            f"P_VIS: buffers for chunks {self.sizes} (override buckets {[ov_buckets(c // self.sp) for c in self.sizes]}, "
            f"{'fused-head selector' if self.head else 'flat-router vl'}; upload on CQ{self.cq_up if self.cq_up is not None else '0 (worker)'}) in {time.perf_counter() - t0:.2f} s"
        )

    # ---- install
    @classmethod
    def install(cls, runtime, chunk_sizes=None, log=print):
        """P_VIS=1: the hooks on ``runtime`` (DS41PrefillRuntime) and its model. Call after build_runtime, before
        compile (the MoE heads' extended biases are attached when the heads are built: their first call)."""
        global ACTIVE
        self = cls(runtime, chunk_sizes, log)
        runtime.vision = self
        self.model.vis = self
        ACTIVE = self
        if self.head:
            from .moe_block_v2_adapter import TtMoEBlockV2Layer

            orig = TtMoEBlockV2Layer._head_weights
            if not getattr(orig, "_p_vis", False):

                def _head_weights(L, blk):
                    out = orig(L, blk)
                    v = ACTIVE
                    if v is not None and L.head_w is not None and id(L.head_w) not in v._seen:
                        v.attach(L, blk)
                        out = orig(L, blk)  # (MoEBlockWeights again, over the patched head weights)
                    return out

                _head_weights._p_vis = True
                TtMoEBlockV2Layer._head_weights = _head_weights
            for L in self._moe_layers():  # (heads already built: a late install)
                if L.head_w is not None and id(L.head_w) not in self._seen:
                    self.attach(L, L.block())
        log(
            f"P_VIS: installed (MoE {'fused head: extended router bias + selector' if self.head else 'flat router: vl rows'}, Engram sentinel {self.sentinel})"
        )
        return self

    def _moe_layers(self):
        from .moe_block_v2_adapter import TtMoEBlockV2Layer

        blocks = getattr(self.model, "blocks", None) or {}
        return [b.moe_block for b in blocks.values() if isinstance(getattr(b, "moe_block", None), TtMoEBlockV2Layer)]

    def attach(self, L, blk):
        """one MoE layer (TtMoEBlockV2Layer: ``head_w``, ``ck``, ``layer``, ``perm``): its extended router bias"""
        ttnn = self.ttnn
        assert blk.splits == 1 and blk.row_blocks == 1, (
            f"P_VIS bias_vl: the head must route the chunk in one call, one row block (splits {blk.splits}, row blocks "
            f"{blk.row_blocks}): the feeder reads the bias once a call"
        )
        self._check_plan(blk)
        hw = L.head_w
        lay = int(L.layer)
        ext = self._ext.get(lay)
        if ext is None:
            p = f"layers.{lay}.ffn.gate."
            b = L.ck.weight(p + "bias", torch.float32)[L.perm].float()
            bv = L.ck.weight(p + "bias_vl", torch.float32)[L.perm].float()
            assert (
                int(hw.router_bias.shape[0]) == b.numel() and int(hw.router_bias.shape[-1]) == LANES
            ), f"router_bias {tuple(hw.router_bias.shape)} vs {b.numel()} experts"
            rows = torch.from_numpy(ext_bias_rows(b, bv, self.sel_address))
            ext = self._ext[lay] = self._rep(rows, ttnn.int32, ttnn.TILE_LAYOUT)
        hw.router_bias = ext  # (MoEHeadWeights.router_bias is read-write; the feeder reads it at every call)
        self._seen.add(id(hw))

    def _check_plan(self, blk):
        """one router iteration (the bias is read once a call): the head plan's layout names its iterations when > 1"""
        try:
            from .moe_block_v2_adapter import _mb

            fit = _mb().plan_moe_head(blk.resources, blk.dtypes, blk.accumulators)
            desc = repr(fit.planned[0].layout) if fit and fit.planned else ""
        except Exception as e:  # noqa: BLE001 (a binding without plan_moe_head: say so, do not guess)
            self.log(f"P_VIS bias_vl: head plan not readable ({type(e).__name__}: {e}); router iterations unchecked")
            return
        assert "router iterations" not in desc, f"P_VIS bias_vl: the head runs several router iterations ({desc})"

    # ---- per chunk
    def _upload_cq(self):
        v = os.environ.get("P_VIS_UPLOAD_CQ", "1")
        if v == "0":
            return None
        cq = int(v)
        try:  # (MeshDevice has no CQ-count query in Python: an event on that queue throws when it is not open)
            self.ttnn.record_event(self.mesh, cq)
        except Exception:  # noqa: BLE001 (a mesh opened with one CQ: the upload stays on CQ0, from the worker)
            return None
        return cq

    def _upload_job(self, vc, free_ev):
        """worker thread: the chunk's override index / keep index / table (+ flat-router vl) -> their device buffers on
        CQ ``cq_up`` after ``free_ev`` -> (W, Kb, ready event or None)"""
        ttnn = self.ttnn
        t0 = time.perf_counter()
        W = vc.n // self.sp
        assert W in self.ov, f"P_VIS: chunk {vc.n} not prepared ({self.sizes})"
        idx, idx2, table, kb = pack_override(vc, self.sp)
        h_idx = self._host(idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None))
        h_idx2 = self._host(idx2, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None))
        h_tab = self._host(table.reshape(self.sp * kb, self.dim), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (0, 1))
        h_vl = (
            None if self.head else self._host(vl_rows(vc.mask, self.sp, W), ttnn.float32, ttnn.TILE_LAYOUT, (0, None))
        )
        d_idx, d_idx2, tables = self.ov[W]
        cq = self.cq_up
        if cq is not None and free_ev is not None:
            ttnn.wait_for_event(cq, free_ev)
        ttnn.copy_host_to_device_tensor(h_idx, d_idx, cq_id=cq)
        ttnn.copy_host_to_device_tensor(h_idx2, d_idx2, cq_id=cq)
        ttnn.copy_host_to_device_tensor(h_tab, tables[kb], cq_id=cq)
        if h_vl is not None:
            ttnn.copy_host_to_device_tensor(h_vl, self.vl[W], cq_id=cq)
        ready = ttnn.record_event(self.mesh, cq) if cq is not None else None
        self.t_job = time.perf_counter() - t0
        return W, kb, ready

    def prefetch(self, vc: VisChunk | None):
        """start the override upload of a coming image chunk now (worker thread, CQ ``cq_up``), so it runs while the device
        still works on the previous chunk; ``begin`` with the same VisChunk then finds it. Text chunks: nothing."""
        if vc is None or not vc.any:
            return
        if self._job is not None and self._job[0] is vc:
            return
        if self._dev_index(vc) is not None:  # (the tower's rows are on the device: nothing to upload)
            return
        if self._ov_pending:  # (the current image chunk's override has not read the buffers yet: start after it)
            self._deferred = vc
            return
        self._job = (vc, self._pool.submit(self._upload_job, vc, self._free_ev))

    def begin(self, vc: VisChunk | None, start: int, n: int | None = None):
        """before the chunk at ``start`` (``n`` rows, the model's chunk): the selector (CQ0, a 4 KB page a chip: written
        for an image chunk and once after one) and the override upload (prefetched or started now) of an image chunk"""
        ttnn = self.ttnn
        n = int(n or self.model.chunk)
        W = n // self.sp
        has = vc is not None and vc.any
        if has:
            assert vc.n == n and vc.start == int(
                start
            ), f"P_VIS: VisChunk [{vc.start}, +{vc.n}) for the chunk [{start}, +{n})"
        t0 = time.perf_counter()
        dev = self._dev_index(vc) if has else None
        if has and dev is None and (self._job is None or self._job[0] is not vc):
            if self._ov_pending:  # (a chunk whose override never ran: nothing reads the buffers any more)
                self._ov_pending, self._deferred = False, None
            self.prefetch(vc)
        if self.head and (has or self._sel_dirty):
            words = selector_pages(vc.mask.numpy() if has else np.zeros(n, dtype=bool), self.sp, W)
            ttnn.copy_host_to_device_tensor(
                self._host(
                    torch.from_numpy(words).reshape(self.sp, 1, 32, 32), ttnn.int32, ttnn.TILE_LAYOUT, (0, None)
                ),
                self.sel,
            )
            self._sel_dirty = has
        self.cur = None
        self._cur_mask = None
        if has and dev is not None:  # the device path: the index maps go up in ONE copy (CQ 0, 25 KB a chip)
            idxs, idx2 = dev
            ttnn.copy_host_to_device_tensor(
                self._host(fuse_index(idx2, idxs, MAX_WAVES), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None)),
                self.dov[W],
            )
            pairs = [(self._waves[wid], 1 + k) for k, wid in enumerate(idxs)]
            if not self.head:
                ttnn.copy_host_to_device_tensor(
                    self._host(vl_rows(vc.mask, self.sp, W), ttnn.float32, ttnn.TILE_LAYOUT, (0, None)), self.vl[W]
                )
            self.cur = ("dev", W, pairs)
            self._cur_mask = vc.mask
            self.path = "device"
            self.stats["chunk_device_path"] += 1
        elif has:
            W_, kb, ready = self._job[1].result()  # (the host waits for the job's enqueue, the device for its event)
            self._job = None
            self.cur = (W_, kb, ready)
            self._cur_mask = vc.mask
            self._ov_pending = True
            self.path = "host"
            self.stats["chunk_host_path"] += 1
        self.t_upload = time.perf_counter() - t0

    def end(self):
        self.cur = None
        self._cur_mask = None

    def engram_ids(self, ids, valid: int | None = None):
        """the chunk's host ids -> the sentinel at its image positions (ids itself for a text chunk)"""
        if self._cur_mask is None or self.sentinel is None:
            return ids
        return engram_ids(ids, self._cur_mask, self.sentinel, valid)

    def vl_for(self, rows: int):
        if self.cur is None or self.head:
            return None
        W = self.cur[1] if self.cur[0] == "dev" else self.cur[0]
        assert rows == W, (rows, W)
        return self.vl[W]

    def override(self, e):
        """model.embed: the embedding's output (per chip the SP row's W natural rows x DIM/TP) -> e * keep + ov for a
        chunk with images (consumes e), e itself otherwise"""
        if self.cur is None:
            return e
        if self.cur[0] == "dev":
            return self._override_dev(e, self.cur[1], self.cur[2])
        return self._override(e, *self.cur)

    def _override_dev(self, e, W, pairs):
        """the device path: e * KEEP[idx2] + sum over the chunk's tower waves of table_w[idx_w]"""
        ttnn = self.ttnn
        from .cores import max_grid

        w = self.dim // self.tp
        emb = lambda i, t: ttnn.bringup.embedding(  # noqa: E731
            i,
            t,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            max_grid=max_grid(),
        )
        f = self.dov[W]
        part = lambda k: ttnn.slice(f, [0, k * W], [1, (k + 1) * W])  # noqa: E731  (the fused index's k-th map)
        i2 = part(0)
        keep = emb(i2, self.keept)
        ttnn.deallocate(i2)
        ov = None
        for table, k in pairs:
            ix = part(k)
            o = emb(ix, table)
            ttnn.deallocate(ix)
            if ov is None:
                ov = o
            else:
                s_ = ttnn.add(ov, o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(ov)
                ttnn.deallocate(o)
                ov = s_
        e4 = ttnn.reshape(e, [1, 1, W, w])
        o4 = ttnn.reshape(ov, [1, 1, W, w])
        k4 = ttnn.reshape(keep, [1, 1, W, w])
        m = ttnn.multiply(e4, k4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.add(m, o4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in (m, k4, keep, o4, ov, e4, e):
            if t.is_allocated():
                ttnn.deallocate(t)
        return out

    # ---- the device path: the tower's output, still on the mesh
    def attach_tower(self, vision, wave_slots: int | None = None):
        """P_VIS device path: ``vision`` (rel7's DSV41Vision on this mesh) hands each wave's aligner output to
        ``wave_sink``. A POOL of ``wave_slots`` wave tables (default P_VIS_WAVE_SLOTS, else 4; coordinator 12-03: start at
        B / 2) is allocated HERE, so this must run before rel7's first trace capture (the trace-order rule: nothing
        allocated after a capture may outlive a replay). A slot is [WAVE_HEAD + SP NT, dim / TP] bf16 a chip (NT = the
        largest aligner bucket): 5.25 MB a chip at NT 1024 on 4x8. The learned start / end / newline vectors go up once.
        """
        ttnn = self.ttnn
        d4 = torch.zeros(WAVE_HEAD, self.dim, dtype=torch.bfloat16)
        d4[DELIM_ROW[DELIM_START]] = vision.delim["image_start"].reshape(-1)
        d4[DELIM_ROW[DELIM_END]] = vision.delim["image_end"].reshape(-1)
        d4[DELIM_ROW[DELIM_NEWLINE]] = vision.delim["image_newline"].reshape(-1)
        self.delim4 = self._dev(d4, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (None, 1))
        from models.demos.blackhole.deepseek_v41_flash.tt.vision import AL_BUCKETS

        self.al_buckets = tuple(AL_BUCKETS)
        self.alloc_slots(
            int(wave_slots if wave_slots is not None else os.environ.get("P_VIS_WAVE_SLOTS", "4")), max(AL_BUCKETS)
        )
        vision.wave_sink = self.wave_sink
        t_w = time.perf_counter()
        self.warm_device()  # (pone F-S10: the device path's programs now, before rel7's captures)
        self.log(f"P_VIS: device path programs warmed in {time.perf_counter() - t_w:.1f} s")
        self.log(
            f"P_VIS: device path on ({len(self._slots)} wave slots of {self.slot_rows} rows, "
            f"{len(self._slots) * self.slot_rows * (self.dim // self.tp) * 2 / 2**20:.1f} MiB a chip; aligner buckets {self.al_buckets})"
        )

    def alloc_slots(self, k: int, nt_max: int):
        """the wave slot pool (persistent: before rel7's first capture)"""
        ttnn = self.ttnn
        self.nt_max = int(nt_max)
        self.slot_rows = WAVE_HEAD + self.sp * self.nt_max
        w = self.dim // self.tp
        self._slots = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.slot_rows, w]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(int(k))
        ]
        self._slot_keys = [set() for _ in range(int(k))]
        self._waves = {}

    def wave_sink(self, out, metas, nt_pad):
        """the tower's wave output ``out`` (each chip of mesh row i: image i's aligner rows [1, 1, nt_pad, dim], every
        column the whole dim) -> a free wave slot on every chip: the zero row, the delimiters, then image i at rows
        WAVE_HEAD + i NT (its column slice; NT = the largest bucket, the tower rows padded to it; ttnn.copy into the slot).
        Bit-identical to the rows
        the host reads back (a slice and copies). No free slot: nothing kept, the chunks take the host path (counted).
        """
        ttnn = self.ttnn
        from . import ccl
        from .common import SP_AXIS, TP_AXIS

        if (
            os.environ.get("P_VIS_REPLICA_CHECK", "0") == "1"
        ):  # V1 (vision bug 1): every column's copy of the all-reduced
            self.replica_check(out, metas)  # tower output of a mesh row must be bit-identical (a host read: debug only)
        free = [i for i, ks in enumerate(self._slot_keys) if not ks]
        if not free:
            self.stats["wave_fallback"] += 1
            return
        sl = free[0]
        w = self.dim // self.tp
        src = out
        if int(nt_pad) < self.nt_max:  # (one slot shape: every wave padded to the largest aligner bucket)
            src = ttnn.pad(out, [(0, 0), (0, 0), (0, self.nt_max - int(nt_pad)), (0, 0)], value=0.0)
        part = ttnn.mesh_partition(src, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if src is not out:
            ttnn.deallocate(src)
        g = ccl.all_gather(part, 2, SP_AXIS)
        ttnn.deallocate(part)
        rm = ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(g)
        rm2 = ttnn.reshape(rm, [self.sp * self.nt_max, w])
        # (concat's output_tensor is unsupported on this tree - concat.cpp TT_FATAL, G1 04:27Z: the table goes into the
        # slot with ttnn.copy, a preallocated ROW_MAJOR output of the same shape)
        table = ttnn.concat([self.delim4, rm2], dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if rm2.is_allocated():
            ttnn.deallocate(rm2)
        if rm.is_allocated():
            ttnn.deallocate(rm)
        ttnn.copy(table, self._slots[sl])
        ttnn.deallocate(table)
        self._waves[sl] = self._slots[sl]
        for i, key, _nt in metas:
            old = self._rows_of.get(key)
            if old is not None:  # (an image encoded again: its newest rows)
                self._slot_keys[old[0]].discard(key)
            self._rows_of[key] = (sl, WAVE_HEAD + int(i) * self.nt_max)
            self._slot_keys[sl].add(key)
        self.stats["wave_slot_used"] += 1
        self._rows_ver += 1

    def replica_check(self, out, metas):
        """V1: the tower's aligner output is all-reduced over the columns, so the 8 column copies of each mesh row are
        bit-identical; a second CCLManager created after the model's persistent L1 (vision bug 1) made them differ. ->
        mismatching (mesh row, column) pairs; logged as 'P_VIS replica check'."""
        ttnn = self.ttnn
        devs = ttnn.get_device_tensors(out)
        bad = []
        for i, key, nt in metas:
            ref = ttnn.to_torch(devs[int(i) * self.tp]).reshape(-1, self.dim)[: int(nt)]
            for c in range(1, self.tp):
                t = ttnn.to_torch(devs[int(i) * self.tp + c]).reshape(-1, self.dim)[: int(nt)]
                if not torch.equal(t.view(torch.int16), ref.view(torch.int16)):
                    bad.append((int(i), c))
        self.stats["replica_checks"] = self.stats.get("replica_checks", 0) + 1
        self.stats["replica_mismatch"] = self.stats.get("replica_mismatch", 0) + len(bad)
        self.log(
            f"P_VIS replica check: {len(metas)} images, {'ok' if not bad else f'MISMATCH at (mesh row, column) {bad}'}"
        )
        return bad

    def new_step(self, live_keys=None):
        """a new prefill step: the slots whose images no live request holds any more are free again (``live_keys``: the
        content keys of every live VisionSeq; rel7's prepare_step passes them). None: nothing is freed."""
        if live_keys is None:
            return
        live = set(live_keys)
        gone = [k for k in self._rows_of if k not in live]
        for k in gone:
            sl = self._rows_of.pop(k)[0]
            self._slot_keys[sl].discard(k)
        for sl, ks in enumerate(self._slot_keys):
            if not ks:
                self._waves.pop(sl, None)
        if gone:
            self._rows_ver += 1

    def free_slots(self):
        """every slot free (tests, warm-up)"""
        self._rows_of.clear()
        for ks in self._slot_keys:
            ks.clear()
        self._waves.clear()
        self._rows_ver += 1

    def _dev_index(self, vc):
        if not self._rows_of or vc is None or not vc.any:
            return None
        hit = getattr(vc, "_pvis_dev", None)  # (prefetch and begin ask for the same chunk: pack once a rows_of version)
        if hit is not None and hit[0] == self._rows_ver:
            return hit[1]
        got = pack_wave_index(vc, self.sp, self._rows_of)
        got = None if got is None or len(got[0]) > MAX_WAVES else got
        vc._pvis_dev = (self._rows_ver, got)
        return got

    def _override(self, e, W, kb, ready=None):
        ttnn = self.ttnn
        from .cores import max_grid

        idx, idx2, tables = self.ov[W]
        w = self.dim // self.tp
        if ready is not None:
            ttnn.wait_for_event(0, ready)  # (CQ0 waits on the device for the upload; the host does not)
        emb = lambda i, t: ttnn.bringup.embedding(  # noqa: E731
            i,
            t,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            max_grid=max_grid(),
        )
        ov = emb(idx, tables[kb])
        keep = emb(idx2, self.keept)
        if self.cq_up is not None:
            self._free_ev = ttnn.record_event(
                self.mesh, 0
            )  # (the buffers are read: the next upload may overwrite them)
        e4 = ttnn.reshape(e, [1, 1, W, w])
        o4 = ttnn.reshape(ov, [1, 1, W, w])
        k4 = ttnn.reshape(keep, [1, 1, W, w])
        m = ttnn.multiply(e4, k4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.add(m, o4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in (m, k4, keep, o4, ov, e4, e):
            if t.is_allocated():
                ttnn.deallocate(t)
        if self._ov_pending:
            self._ov_pending = False
            if self._deferred is not None:  # (a prefetch that waited for these buffers)
                vc, self._deferred = self._deferred, None
                self.prefetch(vc)
        return out

    def warm_device(self) -> bool:
        """the device path's programs (wave_sink's pad per aligner bucket + its fixed ops, _override_dev's index slices and embeddings of every
        chunk size) on junk rows, no request state left (the slots freed). Runs inside ``warm`` when the tower is attached, and at the end of
        ``attach_tower`` (pone F-S10, sched g4b_b8_44f: the attach came after ``warm``, so these programs were built at the first image
        request, after rel7's captures). -> False before the attach."""
        if self.delim4 is None or not self._slots:
            return False
        ttnn = self.ttnn
        for nt_pad in self.al_buckets:  # (every aligner bucket)
            dummy = ttnn.from_torch(
                torch.zeros(self.sp, 1, nt_pad, self.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
            )
            self.wave_sink(dummy, [(0, ("__warm__", nt_pad), 1)], nt_pad)
            ttnn.deallocate(dummy)
            sl = self._rows_of[("__warm__", nt_pad)][0]
            for W in self.dov:
                e = ttnn.from_torch(
                    torch.zeros(self.sp, W, self.dim, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 2)),
                )
                pairs = [(self._slots[sl], 1 + k) for k in range(MAX_WAVES)]  # (every slice of the fused index)
                ttnn.deallocate(self._override_dev(e, W, pairs))
            self.free_slots()
        self.stats["wave_slot_used"] = 0
        ttnn.synchronize_device(self.mesh)
        return True

    def warm(self):
        """compile the override's programs for every (chunk, bucket) on junk embeddings (no request state touched);
        call before rel7's first capture. The head path needs no warm-up: the feeder's code is the same program."""
        ttnn = self.ttnn
        w = self.dim // self.tp
        t0 = time.perf_counter()
        for W in self.ov:
            for kb in self.ov[W][2]:
                e = ttnn.from_torch(
                    torch.zeros(self.sp, W, self.dim, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 2)),
                )
                ttnn.deallocate(self._override(e, W, kb))
        self.warm_device()
        self.stats["wave_slot_used"] = 0
        if self.cq_up is not None:  # (the event pair on both queues)
            ttnn.wait_for_event(0, ttnn.record_event(self.mesh, self.cq_up))
            ttnn.wait_for_event(self.cq_up, ttnn.record_event(self.mesh, 0))
        ttnn.synchronize_device(self.mesh)
        self.log(
            f"P_VIS: override programs warmed ({sum(len(v[2]) for v in self.ov.values())} kinds) in {time.perf_counter() - t0:.1f} s"
        )
