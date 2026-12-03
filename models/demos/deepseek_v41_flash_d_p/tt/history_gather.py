# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""STATIC_TABLES=off, HISTORY_GATHER=rows (P.74, owner 2026-11-18): the KV source's compressed history gathered over
the mesh every chunk into a persistent buffer per chip, allocated with the served compressed caches (load / state
build) for their whole context and reused by every chunk, user (slot) and KV source.

The gather is ONE stock ttnn.experimental.high_bw_all_gather straight from the source's served cache (the engine's
ND-sharded [slots x layers, 1, rows, 512] tensor, tt/served.py): ``input_batch_index`` picks the (slot, layer) slab,
``gathered_dim_size`` = owners x L moves only each chip's first L local rows (the chunk periods a query of this chunk
can reach), and every owner q lands at its FIXED slot [q R, q R + L) of the output, R = the slab's local rows
(rows past L keep old bytes; no index ever points there). A TP-dedup cache (every chip its own stripes) is gathered
over the whole mesh (cluster_axis=None, row-major rank q = r TP + c: the compressed caches' chip-linear owner order;
the Galaxy's FABRIC_2D_TORUS_XY: two Hamiltonian cycles, every chip's four links); a TP-replicated one over SP.
No slice copy of the slab, no TP / SP intermediate, no allocation per chunk (P.73's ``rows_axes``: slice -> TP gather
-> SP gather, each a new tensor; ``tiles``: + tilize / untilize).

Table row of group j (tt/sparse_attention._topk_rows with stride R instead of nb hs): q R + b hs + j mod hs. The same
bf16 rows as every other path (a data move): sparse_sdpa reads the same keys per query.

The buffers are [1, 1, owners R, 512] bf16 ROW_MAJOR DRAM interleaved: ONE per distinct table size (owners x slab
rows), shared by every chunk, user and KV source of that size, held by each KV source's compressed cache
(tt/compressor.TtServedRows.hold_history) whose history some attention gathers in the model's DECODER_SKIP mode
(TtDS41Model.history_sources: under decode not layer 20's ratio-1 source, whose readers are all decoder layers) and
freed with the last of them. The owner asked for one buffer; the stock op's output
must be exactly the worst-case shape of its input (owners x the slab's rows), and ttnn has no Python view of a buffer
prefix of another volume (ttnn.view / experimental.view check the volume; a MeshBuffer view is C++ only), so a model
whose sources have two ratios (1 and 2: R and R / 2 rows) holds two: 1.5x the largest source's table. In serving
every slot's slab has the deployment's rows (the engine's tensors), so that is two buffers for every user.

One buffer serves every source of its size because a source's readers are the layers up to the next source (reference
Config.kv_source_of: the latest source at or before a layer) and the layers run in order: no reader of source A runs
after source B gathered. ``gather`` records which (source cache, start, version) the buffer holds and ``holds`` lets
the memo check it before reusing an entry (a stale hit asserts instead of reading another source's rows).

HISTORY_GATHER_HIDE=on (P.75): the history [0, c S) of a chunk at start (c = start // S: every owner's first c hs
local rows, complete before the chunk) does not depend on the chunk. ``prefetch`` gathers it at the first engram
layer's wait for its host rows (tt/model.TtDS41Model.prefetch_history; the device idles there, P.73), each source into
a buffer of its own (key (rows, source layer): the three sources' histories live at once; shared by every user).
At the source's layer ``gather`` then moves only the chunk's own periods [c hs, nb hs) (1 or 2 an owner): sliced
from the slab, gathered into a small persistent buffer [owners m, 512] (key ("tail", owners m)) and slice_written
(viewed [1, owners, m, 512] -> [1, owners, R, 512]) into rows [q R + c hs, q R + nb hs): the same bytes at the same
rows as one gather of [0, nb hs) (a data move), so the table, the index and sparse_sdpa are bit-identical. A chunk
whose prefetch did not run (no engram layer loaded, a re-run, a cache written since) gathers everything as before;
every chunk start clears the markers (``new_chunk``, FIX.39: an outside write never bumps ``version``).

HISTORY_FORMAT=bfp4 (P.77, OWNER DECISION 2026-11-18: the 4-bit compressed-KV path, as the reference's fp4 history):
the buffers hold 320 B bfloat4_b row records ([1, 1, owners R, 320] uint8, the layout of tt/compressor.AttnTable's
bfp4_rows table) instead of bf16 rows, read by the sdpa fork's ROW_BFP4 + kv_window. Every gather first packs the
chip's OWN served bf16 rows (``_pack``: slice of the slab -> tilize -> ttnn.bringup.ckv_bfp4, round to nearest even,
prepared) into a local record buffer [1, 1, R, 320] (one per slab size, shared by every source: the sources' gathers
run in order on one queue), and the gather moves the records (P.11's pack-before-gather: 320 instead of 1024 B a row
over the fabric). The records are a function of each served row alone (a row's 32 shared exponents are its own), so a
prefetch + tail gives the bytes of a full gather, and an outside-written slot gives the bytes of a self-written one
(derived from the served rows every chunk; no private copy). The served cache stays bf16 (decode reads it).
"""

from __future__ import annotations

import ttnn

from . import ccl
from .ccl import dealloc
from .common import DRAM, SP_AXIS, TP_AXIS
from .cores import max_grid, sub_cores, to_tile
from .settings import settings


def mode() -> str:
    """The effective HISTORY_GATHER (P1D item G, 2026-12-02): rows (one whole-mesh high_bw_all_gather, cluster_axis
    None) needs a 2D fabric (TT_FATAL high_bw_all_gather_device_operation.cpp:540 on FABRIC_1D / _RING [M mock .32]),
    so on a 1D fabric rows runs as rows_axes (stock per-axis gathers, TP then SP). Every model reader of the setting
    goes through here (the fabric is open by the time a model is built)."""
    from . import route_1d

    m = settings.get("HISTORY_GATHER")
    if m == "rows" and route_1d.is_1d() and settings.get("HISTORY_ROWS_TRANSPORT") == "mesh":
        return "rows_axes"  # (the path before HISTORY_ROWS_TRANSPORT: rows -> rows_axes on 1D)
    return m


def axes_transport() -> bool:
    """P1D HISTORY_ROWS_TRANSPORT: HISTORY_GATHER=rows moves its rows (bf16, or P.77's bfp4 records) with per-axis
    gathers (TP then SP, stock high_bw_all_gather a cluster axis; FABRIC_1D-capable) into compact staging, then
    slice_writes them into the persistent buffer's fixed owner slots (q R + row): the same bytes at the same rows as
    the whole-mesh gather (cluster_axis None, 2D only). auto: axes on a 1D fabric, the mesh gather on 2D."""
    from . import route_1d

    t = settings.get("HISTORY_ROWS_TRANSPORT")
    return t == "axes" or (t == "auto" and route_1d.is_1d())

WIDTH = 512  # a compressed row (bf16)
REC = 320  # P.77: a bfloat4_b row record (ttnn.bringup.ckv_bfp4; tt/compressor.BFP4_ROW_BYTES)
PACK_BUCKET = 2048  # P.77: a whole-history pack covers [0, L) rounded up to this (few prepared programs, ~R / 2048)


def bfp4_on() -> bool:
    """HISTORY_FORMAT=bfp4 (P.77): the gathered history as 4-bit row records (read at a buffer's allocation)."""
    return settings.get("HISTORY_FORMAT") == "bfp4"


class HistoryBuffer:
    """One persistent gather output of one mesh: [1, 1, rows, WIDTH] bf16 ROW_MAJOR DRAM interleaved (``bfp4``, P.77:
    [1, 1, rows, REC] uint8 row records); ``users``: the caches that acquired it."""

    def __init__(self, mesh, rows: int, owners: int | None = None, bfp4: bool = False):
        self.mesh, self.rows, self.users = mesh, int(rows), 0
        self.bfp4 = bool(bfp4)
        self.width = REC if self.bfp4 else WIDTH
        self.tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.rows, self.width]),
            ttnn.uint8 if self.bfp4 else ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            DRAM,
        )
        self.owner = None  # (id(cache), start, version) of the rows it holds
        self.pre = None  # P.75: (id(cache), start, version, h) of a prefetched history (rows [q R, q R + h))
        self.view = None  # P.75: [1, owners, rows / owners, WIDTH], a view of ``tensor`` (the slice_write's operand)
        if owners is not None:
            assert self.rows % owners == 0, (self.rows, owners)
            self.view = ttnn.reshape(self.tensor, [1, owners, self.rows // owners, self.width])
            assert self.view.buffer_address() == self.tensor.buffer_address(), "P.75: the 4-D view must not copy"

    def free(self) -> None:
        if self.tensor.is_allocated():
            ttnn.deallocate(self.tensor)


class Held:
    """A gathered history that lives in a persistent buffer (tt/sparse_attention.ChunkMemo and the callers never
    free it: it is not a ttnn.Tensor)."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: ttnn.Tensor):
        self.tensor = tensor


_BUF: dict = {}  # id(mesh) -> (mesh, {rows: HistoryBuffer})
LATE: list = []  # (id(cache), start) of gathers whose cache held no buffer yet (acquired then; diagnostic)


def owners_and_axis(mesh, dedup: bool):
    """(chips holding distinct rows, the gather's cluster_axis): the whole mesh (None) for a TP-dedup cache on a
    split TP axis, else SP."""
    sp, tp = mesh.shape[SP_AXIS], mesh.shape[TP_AXIS]
    if dedup and tp > 1:
        return sp * tp, None
    assert sp > 1, "HISTORY_GATHER=rows: one chip holds the whole history (no gather)"
    return sp, SP_AXIS


def acquire(mesh, rows: int, key=None, owners: int | None = None, tails: tuple = (), bfp4: bool | None = None) -> None:
    """A KV source's compressed cache at build (load / state): the buffer of ``rows`` (made by the first, shared by
    the rest; ``key``: P.75's per-source key (rows, layer), default the size) and the gather's semaphores. ``tails``
    (P.75): the chunk-period row counts a source's tail gather moves an owner; their small buffers (owners x m rows)
    are shared by every source. HISTORY_FORMAT=bfp4 (P.77): record buffers, plus the local record buffer of the
    slab size R = rows / owners (key ("loc", R), [1, 1, R, REC]: each chip packs its own rows there)."""
    hit = _BUF.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        hit = _BUF[id(mesh)] = (mesh, {})
    key = int(rows) if key is None else key
    bfp4 = bfp4_on() if bfp4 is None else bfp4
    for k, n, own, b4 in _wanted(key, rows, owners, tails, bfp4):
        b = hit[1].get(k)
        if b is None or not b.tensor.is_allocated():
            b = hit[1][k] = HistoryBuffer(mesh, n, own, b4)
        assert b.bfp4 == b4, ("P.77: a history buffer of the other HISTORY_FORMAT is still held", k, b.bfp4)
        b.users += 1
    for axis in (None, SP_AXIS):  # (one semaphore pair a ring geometry, DS41-216; made at load, agent rule 5)
        if axis is None or mesh.shape[axis] > 1:
            ccl._sems(mesh, axis)


def _wanted(key, rows: int, owners: int | None, tails: tuple, bfp4: bool) -> list:
    """(key, rows, owners of the 4-D view or None, bfp4) of every buffer a cache holds."""
    want = [(key, int(rows), owners if (tails or axes_transport()) else None, bfp4)]  # (axes: the view slice_writes)
    want += [(("tail", owners * m) + (("bfp4",) if bfp4 else ()), owners * m, owners, bfp4) for m in tails]
    if bfp4:
        assert owners is not None and int(rows) % owners == 0, ("P.77: the local record buffer's size", rows, owners)
        want.append((("loc", int(rows) // owners), int(rows) // owners, None, True))
    return want


def release(mesh, rows: int, key=None, owners: int | None = None, tails: tuple = (), bfp4: bool | None = None) -> None:
    """The cache freed: the buffer (and P.75's tail buffers, P.77's local record buffer) go with their last user.
    ``bfp4``: the format it was acquired with (default the current setting)."""
    hit = _BUF.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        return
    key = int(rows) if key is None else key
    bfp4 = bfp4_on() if bfp4 is None else bfp4
    for k, _, _, _ in _wanted(key, rows, owners, tails, bfp4):
        b = hit[1].get(k)
        if b is None:
            continue
        b.users -= 1
        if b.users <= 0:
            b.free()
            del hit[1][k]


def _buffer(mesh, key) -> HistoryBuffer | None:
    hit = _BUF.get(id(mesh))
    return hit[1].get(key) if hit is not None and hit[0] is mesh else None


def _key(ckv_cache):
    """The buffer key of a cache (P.75: its own (rows, layer) when hidden; else its size)."""
    k = getattr(ckv_cache, "history_key", None)
    return k if k is not None else ckv_cache.owners * ckv_cache.slab.rows


STATS = {"prefetch": 0, "tail": 0, "full": 0}  # P.75: gathers by kind since load (diagnostic, tests)


def gather(ckv_cache, local_rows: int, start: int) -> tuple[ttnn.Tensor, int]:
    """The first ``local_rows`` compressed rows of every owner of ``ckv_cache`` (tt/compressor.TtServedRows) ->
    the persistent buffer of its size (owner q at row q R), returns (the buffer [1, 1, owners R, WIDTH], R)."""
    slab = ckv_cache.slab
    mesh = ckv_cache.mesh
    owners, axis = owners_and_axis(mesh, ckv_cache.tp_axis is not None)
    assert owners == ckv_cache.owners, (owners, ckv_cache.owners)
    R = slab.rows
    assert slab.width == WIDTH and slab.tensor.dtype == ttnn.bfloat16, (slab.width, slab.tensor.dtype)
    assert R % 32 == 0, ("the slab's rows pack in whole tiles (P.77) and gather as before", R)
    assert 0 < local_rows <= R, (local_rows, R)
    buf = _buffer(mesh, _key(ckv_cache))
    assert buf is not None, (
        f"HISTORY_GATHER=rows: no history buffer {_key(ckv_cache)} (acquired by tt/compressor.TtServedRows; "
        f"held: {list((_BUF.get(id(mesh)) or (None, {}))[1])})"
    )
    pre, buf.pre = buf.pre, None
    if (
        pre is not None
        and pre[:2] == (id(ckv_cache), start)
        and 0 <= ckv_cache.version - pre[2] <= 1  # (the chunk's own write only: rows >= start, past the history)
        and pre[3] < local_rows
    ):  # P.75: the history is there; only the chunk's own periods move
        _tail(ckv_cache, buf, pre[3], local_rows, owners, axis)
        STATS["tail"] += 1
    else:
        _full(ckv_cache, buf, local_rows, owners, axis)
        STATS["full"] += 1
    buf.owner = (id(ckv_cache), start, ckv_cache.version)
    return buf.tensor, R  # (the kept tensor, not the op's new wrapper: DS41-149)


def _axes_rows(ckv_cache, buf: HistoryBuffer, lo: int, hi: int, owners: int) -> None:
    """P1D (HISTORY_ROWS_TRANSPORT axes): every owner's local rows [lo, hi) -> rows [q R + lo, q R + hi) of ``buf``:
    (bfp4: packed into the local record buffer first) the rows sliced, gathered over TP (a TP-dedup cache) then SP
    into compact staging [1, 1, owners (hi - lo), w] (owner order r TP + c, the whole-mesh gather's), viewed
    [1, owners, hi - lo, w] and slice_written into ``buf.view``."""
    from .page_copy import on as pos_dynamic
    from .page_copy import pages_of

    mesh = buf.mesh
    m = hi - lo
    assert buf.view is not None and 0 <= lo < hi, ("P1D axes: the buffer's 4-D view", lo, hi)
    if buf.bfp4:
        loc = _pack(ckv_cache, lo, hi)
        if pos_dynamic():
            part = pages_of(loc, lo, m, [1, 1, m, REC])
        else:
            part = ttnn.slice(loc, [0, 0, lo, 0], [1, 1, hi, REC], memory_config=DRAM, sub_core_grids=sub_cores(loc))
    else:
        part = ckv_cache.slab.slice_rows(lo, hi)
    src = part
    dedup = owners > mesh.shape[SP_AXIS]
    for axis in ((TP_AXIS, SP_AXIS) if dedup else (SP_AXIS,)):
        out = ccl.all_gather(src, 2, axis)
        if src is not part:
            dealloc(src)
        src = out
    dealloc(part)
    view = ttnn.reshape(src, [1, owners, m, buf.width])
    ttnn.bringup.slice_write(view, buf.view, [0, 0, lo, 0], [1, owners, hi, buf.width], [1, 1, 1, 1], max_grid=max_grid())
    dealloc(src)


def _full(ckv_cache, buf: HistoryBuffer, local_rows: int, owners: int, axis) -> None:
    """Every owner's first ``local_rows`` local slab rows -> its fixed slot of ``buf`` (bfp4, P.77: packed into the
    chip's local record buffer first, the records gathered)."""
    if axes_transport():  # P1D: per-axis gathers + slice_write (FABRIC_1D)
        return _axes_rows(ckv_cache, buf, 0, local_rows, owners)
    slab = ckv_cache.slab
    s0, s1 = ccl._sems(buf.mesh, axis)
    if buf.bfp4:
        loc = _pack(ckv_cache, 0, local_rows)
        ttnn.experimental.high_bw_all_gather(
            loc,
            2,
            buf.tensor,
            cluster_axis=axis,
            num_links=ccl.AG_LINKS,
            gathered_dim_size=owners * local_rows,
            ready_semaphore=s0,
            data_valid_semaphore=s1,
        )
        return
    ttnn.experimental.high_bw_all_gather(
        slab.tensor,
        2,
        buf.tensor,
        cluster_axis=axis,
        num_links=ccl.AG_LINKS,
        input_batch_index=slab.batch,
        gathered_dim_size=owners * local_rows,
        ready_semaphore=s0,
        data_valid_semaphore=s1,
    )


def _pack(ckv_cache, lo: int, hi: int) -> ttnn.Tensor:
    """P.77 (HISTORY_FORMAT=bfp4): the chip's own served bf16 rows [lo, hi) of ``ckv_cache``'s slab -> 320 B
    bfloat4_b records at the same rows of the local record buffer (returned; persistent, never freed by the caller).
    Packs whole tiles: [lo // 32 x 32, ...) up to hi rounded to 32 rows, or, for a whole history (lo 0), to
    PACK_BUCKET rows (the prepared program is one per row count: a growing history would build one a chunk). The
    extra rows past hi are later slab rows (no index reads their records; a later pack overwrites them)."""
    slab = ckv_cache.slab
    R = slab.rows
    loc = _buffer(ckv_cache.mesh, ("loc", R))
    assert loc is not None and loc.bfp4, ("P.77: no local record buffer", R)
    a = lo // 32 * 32
    b = min(-(-hi // (PACK_BUCKET if a == 0 else 32)) * (PACK_BUCKET if a == 0 else 32), R)
    assert 0 <= a < b <= R and (b - a) % 32 == 0, (lo, hi, a, b, R)
    from .page_copy import on as pos_dynamic

    if pos_dynamic():  # MB.4: one call, the rows a runtime value (no program a history length): see _pack_rows
        return _pack_rows(ckv_cache, loc, a, -(-hi // 32) * 32)
    rows = slab.slice_rows(a, b)  # [1, 1, b - a, 512] bf16 ROW_MAJOR DRAM
    tl = to_tile(rows, memory_config=DRAM)
    if tl is not rows:
        dealloc(rows)
    # compact (no per-core args, row0 frozen) where row0 is always 0; the tail's row0 moves: a value slot (prepared)
    ttnn.bringup.ckv_bfp4(tl, loc.tensor, a, prepared=True, compact=a == 0, max_grid=max_grid())
    dealloc(tl)
    # (host metadata only: the full-mesh gather checks its input's dim-2 sharding topology, DS41-291)
    loc.tensor.update_tensor_topology(slab.tensor.tensor_topology())
    return loc.tensor


def pack_own(ckv_cache, n: int) -> tuple[ttnn.Tensor, int]:
    """P1D (HISTORY_GATHER=rows_axes with HISTORY_FORMAT=bfp4): the chip's own first ``n`` served bf16 rows of
    ``ckv_cache``'s slab -> a NEW [1, 1, m, 320] uint8 ROW_MAJOR DRAM record tensor (m = n rounded up to 32: whole
    tiles; the rows past n are later slab rows no index reads), the same records ``_pack`` writes for HISTORY_GATHER=
    rows (a function of each row alone: ttnn.bringup.ckv_bfp4 / POS_DYNAMIC's ckv_bfp4_rows). rows_axes then gathers
    these records over TP and SP (stock per-axis gathers, FABRIC_1D-capable) instead of the bf16 rows: 320 instead
    of 1024 B a row, the bfp4 history rows(bfp4) reads. Returns (records, m)."""
    slab = ckv_cache.slab
    R = slab.rows
    m = -(-int(n) // 32) * 32
    assert 0 < n <= m <= R, (n, m, R)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, m, REC]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, ckv_cache.mesh, DRAM)
    from .page_copy import on as pos_dynamic

    if pos_dynamic():  # (MB.4's one-call pack, straight from the served slab)
        ttnn.bringup.ckv_bfp4_rows(slab.tensor, out, slab.batch * R, m, 0, max_grid=max_grid())
    else:
        rows = slab.slice_rows(0, m)
        tl = to_tile(rows, memory_config=DRAM)
        if tl is not rows:
            dealloc(rows)
        ttnn.bringup.ckv_bfp4(tl, out, 0, prepared=True, compact=True, max_grid=max_grid())
        dealloc(tl)
    return out, m


def full_capacity() -> bool:
    """pone perf-trace, BRING-UP ONLY (PONE_P_TRACE_HIST=full, default off): the rows_axes history gather always moves
    every owner's WHOLE slab (m = the slab's rows): buffers, pack band count, gather extents and the table stride are
    then the same at every start, so a captured chunk replays at any start (the rows a query reads are the same bytes at
    stride R instead of m: the attention output is unchanged). Cost O(capacity) a chunk a source: for the G1 replay
    gate at small max_seq only. The production history read is the store's KVView (ST-2: row_gather_raw, the row count
    from a chunk-scalar word), not this. (The stock gather's prefix extent cannot express the second-axis gather's
    valid rows, owner blocks q R + [0, m), as a prefix: relpf/pone/audit_trace.md section 9.)"""
    import os

    return os.environ.get("PONE_P_TRACE_HIST", "") == "full"


_AXES: dict = {}  # P1D ROWS_AXES_BUFFERS=persistent: id(mesh) -> (mesh, {m, dedup, rec, tp, sp, owner})


def _axes_free(st: dict) -> None:
    for k in ("rec", "tp", "sp"):
        t = st.get(k)
        if t is not None:
            ccl._KEEP.discard(id(t))
            ttnn.deallocate(t, True)
            st[k] = None


def end_chunk() -> None:
    """pone D4 (TRACE_SAFE=on, TtDS41Model.end_chunk): the per-length gather buffers (made again whenever the history
    length m changes, i.e. every chunk) go at the chunk's end instead of at the next chunk's first gather."""
    for _mesh, st in _AXES.values():
        _axes_free(st)
        st["m"] = None
        st.pop("owner", None)


def gather_axes(ckv_cache, n: int, start: int) -> tuple["Held", int]:
    """P1D (HISTORY_GATHER=rows_axes, HISTORY_FORMAT=bfp4, ROWS_AXES_BUFFERS=persistent): ``pack_own`` + the TP / SP
    record gathers into PERSISTENT buffers (one set a mesh, sized for this history's m = n rounded to 32; remade only
    when m changes, i.e. once a chunk, every source of the chunk shares it): the same bytes at the same rows as the
    fresh-tensor path (tensors allocated and freed every source). Returns (Held(the gathered records [1, 1, owners m,
    320]), m). ``holds`` validates a memo hit (a later source of the same chunk reuses the buffers, as rows' buffer)."""
    slab = ckv_cache.slab
    mesh = ckv_cache.mesh
    R = slab.rows
    m = -(-int(n) // 32) * 32
    assert 0 < n <= m <= R, (n, m, R)
    if full_capacity():  # pone perf-trace bring-up (PONE_P_TRACE_HIST=full): every owner's whole slab, one shape a chunk
        m = R
    dedup = ckv_cache.tp_axis is not None and mesh.shape[TP_AXIS] > 1
    hit = _AXES.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        hit = _AXES[id(mesh)] = (mesh, {"m": None})
    st = hit[1]
    if st["m"] != (m, dedup):
        _axes_free(st)
        tp, sp = mesh.shape[TP_AXIS], mesh.shape[SP_AXIS]
        alloc = lambda rows: ttnn.allocate_tensor_on_device(  # noqa: E731
            ttnn.Shape([1, 1, rows, REC]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
        )
        st["rec"] = alloc(m)
        st["tp"] = alloc(tp * m) if dedup else None
        st["sp"] = alloc((tp if dedup else 1) * sp * m)
        for k in ("rec", "tp", "sp"):
            if st[k] is not None:
                ccl.pin(mesh, st[k])
        st["m"] = (m, dedup)
    rec = st["rec"]
    from .page_copy import on as pos_dynamic

    if pos_dynamic():
        ttnn.bringup.ckv_bfp4_rows(slab.tensor, rec, slab.batch * R, m, 0, max_grid=max_grid())
    else:
        rows = slab.slice_rows(0, m)
        tl = to_tile(rows, memory_config=DRAM)
        if tl is not rows:
            dealloc(rows)
        ttnn.bringup.ckv_bfp4(tl, rec, 0, prepared=True, compact=True, max_grid=max_grid())
        dealloc(tl)
    src = rec
    for axis, out in ((TP_AXIS, st["tp"]), (SP_AXIS, st["sp"])):
        if out is None:
            continue
        s0, s1 = ccl._sems(mesh, axis)
        ttnn.experimental.high_bw_all_gather(
            src, 2, out, cluster_axis=axis, num_links=ccl.AG_LINKS, ready_semaphore=s0, data_valid_semaphore=s1
        )
        src = out
    st["owner"] = (id(ckv_cache), start, ckv_cache.version)
    return Held(st["sp"]), m


def _pack_rows(ckv_cache, loc: HistoryBuffer, a: int, b: int) -> ttnn.Tensor:
    """POS_DYNAMIC=on (MB.4): ``_pack``'s rows [a, b) in ONE fork call, ttnn.bringup.ckv_bfp4_rows: each core reads its
    bands' slab rows straight from the served slab (page slab.batch R + row), tilizes them on the core and packs their
    records at rows [a, b) of the local record buffer; the source row, the record row and the band count are per-run
    values, so one program serves every history length, slot and layer (rule 20), with no slice, no tilize op and no
    per-piece dispatches (MB.2's PACK_BUCKET pieces: a page copy on 4 cores + tilize + ckv_bfp4 a 2048 rows, which grew
    with the history: +2 ms device, +5.5 ms host a chunk at 1M, MB.4). The records are a function of each row alone:
    the same bytes as the off path's slice + tilize + ckv_bfp4."""
    slab = ckv_cache.slab
    ttnn.bringup.ckv_bfp4_rows(slab.tensor, loc.tensor, slab.batch * slab.rows + a, b - a, a, max_grid=max_grid())
    loc.tensor.update_tensor_topology(slab.tensor.tensor_topology())
    return loc.tensor


def _tail(ckv_cache, buf: HistoryBuffer, h: int, local_rows: int, owners: int, axis) -> None:
    """P.75: every owner's local rows [h, local_rows) -> rows [q R + h, q R + local_rows) of ``buf`` (its rows below h
    prefetched): a slice of the slab, one gather into the small buffer of that size, one slice_write.
    POS_DYNAMIC=on (MB.2): always the largest tail (2 hs rows: h moved down to local_rows - 2 hs; rows the prefetch
    gathered already, the same bytes again), as page copies: one shape for every chunk."""
    from .page_copy import on as pos_dynamic
    from .page_copy import pages_of

    dyn = pos_dynamic()
    tails = tuple(getattr(ckv_cache, "_history_tails", ()) or ())
    if dyn and tails and local_rows - h < max(tails) <= local_rows:
        h = local_rows - max(tails)
    if axes_transport():  # P1D: the tail over per-axis gathers + slice_write (same rows, same bytes)
        return _axes_rows(ckv_cache, buf, h, local_rows, owners)
    m = local_rows - h
    small = _buffer(buf.mesh, ("tail", owners * m) + (("bfp4",) if buf.bfp4 else ()))
    assert small is not None and buf.view is not None, ("P.75: no tail buffer", owners, m)
    if buf.bfp4:  # P.77: the chunk's own rows packed on their chip first, their records gathered
        loc = _pack(ckv_cache, h, local_rows)
        if dyn:  # MB.2: a page copy (the slice is keyed on h)
            part = pages_of(loc, h, m, [1, 1, m, REC])
        else:
            part = ttnn.slice(
                loc, [0, 0, h, 0], [1, 1, local_rows, REC], memory_config=DRAM, sub_core_grids=sub_cores(loc)
            )
    else:
        part = ckv_cache.slab.slice_rows(h, local_rows)  # [1, 1, m, 512] ROW_MAJOR DRAM interleaved
    # (host metadata only: the slice's own topology is not the slab's dim-2 sharding the full-mesh gather checks)
    part.update_tensor_topology(ckv_cache.slab.tensor.tensor_topology())
    s0, s1 = ccl._sems(buf.mesh, axis)
    ttnn.experimental.high_bw_all_gather(
        part, 2, small.tensor, cluster_axis=axis, num_links=ccl.AG_LINKS, ready_semaphore=s0, data_valid_semaphore=s1
    )
    dealloc(part)
    ttnn.bringup.slice_write(
        small.view, buf.view, [0, 0, h, 0], [1, owners, local_rows, buf.width], [1, 1, 1, 1], max_grid=max_grid()
    )


def new_chunk() -> None:
    """FIX.39 (owner review 2026-11-18): at every chunk start (TtDS41Model.begin_chunk) no buffer holds a prefetched
    history: ``gather`` reuses one only when this chunk's ``prefetch`` made it. ``version`` counts this process's
    writes only; a write from outside (the KV Manager filling a served cache after a store load / d2p pull) never bumps
    it, so a marker left from an earlier chunk (a pipeline stage that starts mid-model: no prefetch before its sources)
    could pass the (cache, start, version) check over rows gathered before that write. Host only."""
    for _, bufs in _BUF.values():
        for b in bufs.values():
            b.pre = None


def prefetch(ckv_cache, start: int, chunk: int) -> bool:
    """P.75 (HISTORY_GATHER_HIDE=on): every owner's history rows [0, c hs) (c = start // chunk: the chunk periods
    complete before this chunk) -> the source's own buffer, before the chunk's first engram wait; ``gather`` at the
    source's layer then moves only the rest. False: nothing to prefetch (c = 0, a cache not hidden)."""
    if getattr(ckv_cache, "history_key", None) is None or not isinstance(ckv_cache.history_key, tuple):
        return False
    owners, axis = owners_and_axis(ckv_cache.mesh, ckv_cache.tp_axis is not None)
    buf = _buffer(ckv_cache.mesh, ckv_cache.history_key)
    assert buf is not None, ("P.75: the source's buffer", ckv_cache.history_key)
    buf.pre = None
    h = (int(start) // int(chunk)) * (ckv_cache.stripe // ckv_cache.ratio)
    if h == 0:
        return False
    assert h <= ckv_cache.slab.rows, (h, ckv_cache.slab.rows)
    _full(ckv_cache, buf, h, owners, axis)
    buf.owner = None  # (rows [0, h) only until ``gather`` completes it)
    buf.pre = (id(ckv_cache), int(start), ckv_cache.version, h)
    STATS["prefetch"] += 1
    return True


def holds(ckv_cache, start: int) -> bool:
    """The buffer of ``ckv_cache``'s size still holds its rows of this start and write version (a memo hit is
    valid: no other source of that size gathered since)."""
    if mode() == "rows_axes":  # P1D: the persistent rows_axes buffers (gather_axes)
        hit = _AXES.get(id(ckv_cache.mesh))
        return hit is not None and hit[1].get("owner") == (id(ckv_cache), start, ckv_cache.version)
    buf = _buffer(ckv_cache.mesh, _key(ckv_cache))
    return buf is not None and buf.owner == (id(ckv_cache), start, ckv_cache.version)
