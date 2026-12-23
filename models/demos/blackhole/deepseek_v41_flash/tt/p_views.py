# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone Ph1 ST-2, the parts common to every D1 option (relpf/pone/DECISIONS.md: D2 = raw fp8 KV rows read by sdpa's
FP8_E4M3 mode, D3 = rel7's own keys as P's key view). Views of rel7's store (tt/p_store.PagedPStore) for P's reads:

  KVView   a KV source's history, entries [0, n), as raw fp8 rows in natural entry order, gathered DMA-only from the user's
           pages (paged_kernels/row_gather_raw.cpp: out[c0 + i] = pool[ids[c0 + i] + base], bytes as they are; audit-p G4
           [M]: 0.0094 us a row on 64 cores, the converting gather 0.149). ids = rel7's page translation of each entry
           (the store's verified pool_row_ids + the source's row offset), SKIP past n; one persistent id list and one
           persistent output of ``max_rows`` per source ratio, made before any capture; a view longer than one call's id list
           (CALL_ROWS, in L1) is gathered in pieces (runtime start c0). Rows of the output past n are stale: the reader
           indexes rows < n only.
  KeyView  rel7's index keys (bfp8(fp4(k)), D3) of entries [0, n) in natural order, bfloat8_b TILE [1, 1, nb, 128]: the
           replicated head slab's rows while n <= n_head (one slice); else the column-sharded k_cache (entry e on column
           e % cols, local slot e // cols): the user's local slots gathered over the row's columns, then put in natural
           order by one embedding over a static per-bucket id list ((e % cols) nl + e // cols). The values are rel7's bfp8
           values (bf16 round trip exact).

Both build on the USER'S MESH ROW (the store's binding). Where a view then lives is D1's question and stays TODO(D1):
row-local (P's chunk on that row: as built), spread (P on all 32 chips: broadcast to every row, ``place``), or a view
cache kept across chunks (append only the new rows). P's block-cyclic key layout for the ring score (fixed block vs
no-ring) is TODO(D1/G1). Host id math is plain torch (G0: tests/test_p_store_cpu.py).
"""
from __future__ import annotations

import torch

from models.demos.blackhole.deepseek_v41_flash.tt.p_store import (
    BFP8_TILE,
    KEY_DIM,
    PAGE_TOKENS,
    SKIP,
    SRC_OFF,
    SRC_RATIO,
    TILES_W,
    mesh_rows_ids,
    pool_row_ids,
    tile_row_ids,
)


def ids_data() -> bool:
    """PONE_STORE_IDS_DATA=1 (perf-trace's rule 2, default off): every per-chunk value of the store's view appends goes to the
    device as data in a persistent id table rewritten in place (no per-chunk runtime argument: a captured chunk replays right).
    """
    import os

    return os.environ.get("PONE_STORE_IDS_DATA", "0") == "1"


def _data_ids(view, n, e0, make):
    """The persistent uint32 [1, len] id table of chunk rows ``n`` of ``view`` (allocated at the first use: under
    PONE_STORE_IDS_DATA warm() makes it before any capture), rewritten in place when the chunk start changes."""
    st = view.store
    tabs = view.__dict__.setdefault("_dids", {})
    cur = view.__dict__.setdefault("_dcur", {})
    ids = make().reshape(1, -1)
    if n not in tabs:
        tabs[n] = st.ttnn.allocate_tensor_on_device(
            st.ttnn.Shape([1, int(ids.shape[-1])]),
            st.ttnn.uint32,
            st.ttnn.ROW_MAJOR_LAYOUT,
            st.md,
            st.ttnn.DRAM_MEMORY_CONFIG,
        )
    if cur.get(n) != int(e0):
        st.ttnn.copy_host_to_device_tensor(st._host(ids.to(torch.int32), dims=(None, None)), tabs[n])
        cur[n] = int(e0)
        st.stats["h2d"] += 1
    return tabs[n]


def _cur_ids(view, n, e0):
    """pone wire (pb2): append's id table, which prepare() (PagedPStore._chunk_body, host, before the chunk) made current for this
    chunk. append never uploads: inside P's chunk-trace capture an h2d is fatal, and a replay never runs append (a lazy refresh
    would leave the captured chunk's ids)."""
    tabs, cur = view.__dict__.get("_dids", {}), view.__dict__.get("_dcur", {})
    assert n in tabs and cur.get(n) == int(e0), (
        f"{type(view).__name__}.append at entry {e0} (rows {n}): id table not current (holds {cur.get(n)}); "
        "the store's chunk() must run prepare() before the chunk"
    )
    return tabs[n]


ROW_B = 512  # an fp8 pool row
CALL_ROWS = 32768  # rows a gather call (its id list in L1: 128 KiB)
KEY_STEP = 32  # key views in tile rows


def rebuild_batch_on() -> bool:
    """PONE_STORE_REBUILD_BATCH=1 (default off): the rebuild at bind packs every source's view into shared pieces (KVCache.rebuild_all)."""
    import os

    return os.environ.get("PONE_STORE_REBUILD_BATCH", "0") == "1"


def rebuild_trace_on() -> bool:
    """PONE_STORE_REBUILD_TRACE=1 (rebuild lever 1, coordinator 12-04; default off): the rebuild at bind replays fixed-shape captured
    pieces (warm_rebuild_trace, before rel7's first capture) with every per-piece value in persistent device tables, instead of
    ~6 (KV) / ~17 (keys) eager dispatches a piece (g1_rbtime [M .45]: host-bound ~6x at 512k)."""
    import os

    return os.environ.get("PONE_STORE_REBUILD_TRACE", "0") == "1"


def rebuild_capture_on() -> bool:
    """PONE_STORE_REBUILD_CAPTURE (default 1): lever 1's pieces are captured as traces. 0: the same pieces run EAGERLY on the same
    persistent tables (identical ops a piece; what a replay would do): the simulated Galaxy (mock) cannot capture a trace
    (g0m_rbtime_trace 03:28Z: segfault in the capture), so its runs build every program this way."""
    import os

    return os.environ.get("PONE_STORE_REBUILD_CAPTURE", "1") == "1"


def rebuild_keys_localsel_on() -> bool:
    """PONE_STORE_REBUILD_KEYS_LOCALSEL=1 (rebuild lever 3, coordinator 12-04 'option 1'; default off; with PONE_STORE_REBUILD_TRACE=1):
    a traced key piece selects BEFORE the SP gather: every mesh row turns its TP-gathered K P entries into every SP row's block
    (bf16 typecast, untilize, embedding with a CONSTANT sel table, bfp8 typecast: K P rows instead of sp K P), the SP gather then
    moves those bfp8 tiles (the same bytes as today's gather), and each chip copies block (the user's mesh row, its own row) through
    a per-group source base table (one h2d a group a bind, as today's sel)."""
    import os

    return os.environ.get("PONE_STORE_REBUILD_KEYS_LOCALSEL", "0") == "1"


def rebuild_call_stats_on() -> bool:
    """PONE_STORE_REBUILD_CALL_STATS=1 (coordinator 12-04 ~07:40Z, c5's slow resume binds under decode; default off): the traced rebuild
    times its own calls inline (no global wrapper: safe beside the server's other threads) into the request's store stats, finish()
    returns them: rb_n_<kind> / rb_ms_<kind> for host (host tensors), h2d (copy_host_to_device_tensor), exec (execute_trace), eager
    (a piece run eagerly), plan (the vectorized tables), capture; rb_pieces_replayed / rb_pieces_eager; rb_captures_in_bind (a
    capture while a request is bound) and rb_captures_total (the store's captures so far: a change between binds = a re-capture).
    """
    import os

    return os.environ.get("PONE_STORE_REBUILD_CALL_STATS", "0") == "1"


def _rb_on(st) -> bool:
    """the flag as read at this rebuild's start (_rb_begin: one environment read a rebuild, not one a call); outside a rebuild (a
    capture) read now"""
    on = st.__dict__.get("_rb_cs")
    return rebuild_call_stats_on() if on is None else on


def _rb_call(st, kind, fn, *a, **k):
    """``fn(*a, **k)``, its host time added to the store's stats (rb_n_<kind>, rb_ms_<kind>) under PONE_STORE_REBUILD_CALL_STATS=1"""
    if not _rb_on(st):
        return fn(*a, **k)
    import time

    t0 = time.perf_counter()
    out = fn(*a, **k)
    ms = 1e3 * (time.perf_counter() - t0)
    st.stats[f"rb_n_{kind}"] = st.stats.get(f"rb_n_{kind}", 0) + 1
    st.stats[f"rb_ms_{kind}"] = round(st.stats.get(f"rb_ms_{kind}", 0.0) + ms, 3)
    return out


def _rb_count(st, key, n=1):
    if _rb_on(st):
        st.stats[key] = st.stats.get(key, 0) + int(n)


def _rb_begin(st):
    """a traced rebuild starts: the flag read once for its calls; the store's capture total so far into the request's stats (finish()
    zeroes it after each request)"""
    st._rb_cs = rebuild_call_stats_on()
    if st._rb_cs:
        st.stats["rb_captures_total"] = int(getattr(st, "rb_captures_total", 0))


_KEPT: dict = {}  # str(trace id) -> the buffers its capture allocated and kept (rebuild_trace_kept)


def rebuild_trace_kept() -> dict:
    """route (4), coordinator 12-04 (rel8's served gate, TRACE_TRACK=gate): every LIVE store rebuild trace -> EXACTLY the buffers its
    capture allocated and kept alive after it: {"MeshTraceId(N)": [entry, ...]}; entry = {trace_id, addr (buffer_address(): the mesh
    buffer, the same base on every device), uid (tensor.buffer_unique_id(): the id the trace-allocation tracker reports; a folded
    view: its buffer's), bytes (max_size_per_bank, when known), label ("kv" none / "keys tb" / "keys rm" / "keys emb" / "keys k8"), dtype, layout, shape,
    layers, ranges: [{device, lo, hi}] (lo = addr, hi = addr + max_size_per_bank, ttnn.reports.get_buffers; absent where that API
    is not)}. A KV rebuild trace keeps nothing (its list is empty); a key group's capture keeps its ttnn ops' outputs (bf16
    typecast, untilize, embedding, bfp8 typecast; reshape views folded into their buffer), each written and fully consumed inside
    every replay of its own trace (no later piece, P chunk or decode replay reads one). Released traces drop out (free_trace).
    """
    import copy

    return copy.deepcopy(_KEPT)


def _trace_key(tid) -> str:
    return str(tid)


_KEPT_READER = {  # (the op that reads each kept buffer inside the same replay, for the overlap checker's log)
    "keys tb": "ttnn.to_layout (untilize)",
    "keys rm": "ttnn.embedding (its table)",
    "keys emb": "ttnn.typecast (to bfp8)",
    "keys k8": "copy_multi (or, LOCALSEL, the SP gather into gs)",
}


def _register_kept(st, tid, tensors, layers):
    """``tensors`` [(label, tensor)] kept by the capture of trace ``tid``: one entry a distinct buffer (+ its per-device bank ranges)
    into the registry, and one log line for log-parsing gates (PONE_STORE_REBUILD_KEPT)"""
    import json
    import re

    key = _trace_key(tid)
    m = re.search(r"(\d+)", key)
    by_addr = {}
    for label, t in tensors:
        a = int(t.buffer_address())
        if a in by_addr:  # (a reshape view shares its source's buffer)
            continue
        uid = getattr(t, "buffer_unique_id", None)
        by_addr[a] = dict(
            trace_id=int(m.group(1)) if m else None,
            uid=int(uid())
            if callable(uid)
            else None,  # (the trace-allocation tracker's buffer id: sched's gate matches on it)
            addr=a,
            label=label,
            reader=_KEPT_READER.get(label, ""),
            dtype=str(t.dtype),
            layout=str(t.layout),
            shape=[int(x) for x in t.shape],
            layers=[int(x) for x in layers],
        )
    if by_addr:
        try:  # (the bank ranges the gate exempts: [address, address + max_size_per_bank) on every device)
            for b in st.ttnn.reports.get_buffers(st.md):
                a = int(b.address)
                if a in by_addr and "DRAM" in str(b.buffer_type):
                    by_addr[a].setdefault("ranges", []).append(
                        dict(device=int(b.device_id), lo=a, hi=a + int(b.max_size_per_bank))
                    )
                    by_addr[a]["bytes"] = int(b.max_size_per_bank)  # (per bank: [addr, addr + bytes) on every device)
        except Exception:  # noqa: BLE001 (no reports API: the addresses alone)
            pass
    _KEPT[key] = list(by_addr.values())
    try:  # (perf-trace's overlap checker: the keeps declared right after the capture, matched there against what it observed)
        from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap as _tov

        if hasattr(_tov, "declare_keeps"):
            keeps = sorted({("DRAM", r["lo"], r["hi"]) for e in _KEPT[key] for r in e.get("ranges", ())})
            _tov.declare_keeps(key, keeps, "store rebuild trace: each keep written and read inside its own replay")
    except ImportError:
        pass
    try:
        from loguru import logger

        logger.info(f"PONE_STORE_REBUILD_KEPT trace {key}: {json.dumps(_KEPT[key])}")
    except ImportError:
        pass


def _unregister_kept(tid):
    _KEPT.pop(_trace_key(tid), None)


def _rb_captured(st, n):
    """a capture of n rebuild pieces: the store's running total (never reset), and the request's count when one is bound"""
    if not n:
        return
    st.rb_captures_total = int(getattr(st, "rb_captures_total", 0)) + int(n)
    if rebuild_call_stats_on():
        st.stats["rb_captures_total"] = st.rb_captures_total
        if st.binding is not None:
            st.stats["rb_captures_in_bind"] = st.stats.get("rb_captures_in_bind", 0) + int(n)


def rebuild_pieces(largest: int) -> list:
    """PONE_STORE_REBUILD_PIECES (rows, ascending; default "8192,<largest>"): the staging sizes rebuild_all chooses from (one program
    set each, warmed)."""
    import os

    v = os.environ.get("PONE_STORE_REBUILD_PIECES", f"8192,{int(largest)}")
    out = sorted({int(x) for x in v.split(",") if x})
    assert out and all(p % 16 == 0 and 0 < p <= CALL_ROWS for p in out), out
    return out


def view_rows(pages: torch.Tensor, layer: int, n: int, nb: int) -> torch.Tensor:
    """Pool rows of source ``layer``'s entries [0, n), int64 [nb], SKIP past n (= PagedKVPool.phys_rows(b, layer, e))."""
    r = SRC_RATIO[int(layer)]
    ids = pool_row_ids(pages, r, 0, int(nb), int(n))
    ids[: int(n)] += SRC_OFF[int(layer)]
    return ids


def key_natural_ids(nb: int, nl: int, cols: int) -> torch.Tensor:
    """int32 [1, nb]: row of entry e in the column-gathered key rows [cols x nl] (column c's local slots at rows c nl ..):
    (e % cols) nl + e // cols."""
    e = torch.arange(int(nb))
    return ((e % cols) * nl + e // cols).to(torch.int32).reshape(1, -1)


def gather_raw(pool, ids, out, n, c0=0, base_row=0, n_cores=64, g=8, n_max=None, row_b=ROW_B):
    """out[c0 + i] = pool[ids[c0 + i] + base_row] for i < n (512 B rows as they are; SKIP ids leave the row). ids uint32 [1, NT]
    per device (c0 % 16 == 0), out ROW_MAJOR with 512 B rows. One program per (n_max, NT, cores, g): n, c0 and base_row are
    runtime values (F-S10: no program per view length). ``n_max`` (default min(NT, CALL_ROWS)): the most rows a call takes
    (its ids staged in each core's L1: 4 n_max bytes)."""
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    md = pool.device()
    NT = int(ids.shape[-1])
    n_max = min(NT, CALL_ROWS) if n_max is None else int(n_max)
    assert int(c0) % 16 == 0 and int(c0) + int(n) <= NT and 0 < int(n) <= n_max, (c0, n, NT, n_max)
    n_cores = max(1, int(n_cores))  # (cores past n return at once: the core count is not tied to n)
    gx = 8 if n_cores <= 64 else int(md.compute_with_storage_grid_size().x)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = ((n_max * 4 + 63) // 64) * 64 + g * int(row_b)
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    ct = [n_max, n_cores, 0, int(row_b), g, NT] + _acc(ids) + _acc(pool) + _acc(out)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_gather_raw.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[
            ids.buffer_address(),
            pool.buffer_address(),
            out.buffer_address(),
            int(base_row),
            int(c0),
            int(n),
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B2 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    return ttnn.generic_op([ids, pool, out], prog)


def vlin_on():
    """DSV41_PH_VLIN=1 (lane rf-phost L2, default off; read at each bind; needs PONE_STORE_VIEW_PREFIX=1): the views' content also
    remembers the APC chain its rows came from, so a bind whose src shares an ancestor with it keeps the common prefix (exact: the same
    pool pages, plus the keys check)"""
    import os

    return os.environ.get("DSV41_PH_VLIN", "0") == "1"


def prep_on():
    """DSV41_PH_PREP=1 (lane rf-phost L4 option 2, default off; read per call): the traced rebuild's host tables (each piece's ids / runs
    host tensors) are content-addressed: computed once for (h, start, piece size, mesh row, the pages they read / the key slots they read)
    and reused, and they can be computed ahead (``prep_rebuild``) on the host while another request's final runs. Pure functions of the
    key: the same bytes go to the device as without the switch."""
    import os

    return os.environ.get("DSV41_PH_PREP", "0") == "1"


_PREP_MAX = 16  # (each view keeps its last few prepared tables: the next request's and the current one's)


def _prep_put(cache, key, val):
    cache[key] = val
    while len(cache) > _PREP_MAX:
        cache.pop(next(iter(cache)))


def view_prefix_mode():
    """PONE_STORE_VIEW_PREFIX (wire 12-03; default off): a bind at h rebuilds only [m, h) of a read view, m = the longest prefix of
    positions the view already holds for this binding. "1": the bind's keys AND its src (the request whose pool rows the binding's
    [0, h) bytes are) match the view's content: bit-exact. Keys-only matching is not offered (coordinator 12-03 23:5xZ: the same tokens
    computed apart, on another chunk grid or from other resume boundaries, can differ at rounding level: no new accuracy class).
    "0": full rebuilds, nothing tracked."""
    import os

    v = os.environ.get("PONE_STORE_VIEW_PREFIX", "0")
    assert v in ("0", "1"), f"PONE_STORE_VIEW_PREFIX={v}: 0 | 1 (keys + src match)"
    return "src" if v == "1" else None


class ViewContent:
    """What a read view holds (PONE_STORE_VIEW_PREFIX): its rows of positions [0, end) equal the pool rows of request ``rid``, whose key
    tokens are ``keys`` (int64 [>= end]: the whole request; image spans as APC key tokens). Advanced by the store's chunk().
    """

    __slots__ = ("keys", "end", "rid", "lin")

    def __init__(self, keys, end, rid, lin=()):
        self.keys, self.end, self.rid = keys, int(end), rid
        self.lin = tuple(
            lin
        )  # (DSV41_PH_VLIN) ((ancestor rid, p), ...): rows [0, p) of rid's chain are also rows [0, p) of this content

    def prefix(self, keys, h, src, mode, lin=None):
        """-> the longest m <= h such that [0, m) of this content is the binding's (``keys``, ``src``), before the unit floor.
        ``lin`` (DSV41_PH_VLIN, lane rf-phost L2; None = off): the binding's chain ((src, big), (src's parent, p), ...): rows [0, p) of the
        binding are rows [0, p) of each listed request (local APC hits share their path's pages). A request in both chains gives the
        common rows, so a sibling of this content's request (same parent, e.g. a repeated prefix) keeps the parent's rows.
        """
        if mode is None or keys is None or self.keys is None:
            return 0
        if src is None or self.rid is None:
            return 0
        if src == self.rid:
            cap = self.end
        elif lin:
            mine = {self.rid: self.end}
            for r, p in self.lin:
                mine[r] = max(mine.get(r, 0), min(int(p), self.end))
            cap = max([min(int(p), mine[r]) for r, p in lin if r in mine] or [0])
            if cap <= 0:
                return 0
        else:
            return 0
        n = min(int(h), int(cap), int(self.keys.shape[0]), int(keys.shape[0]))
        if n <= 0:
            return 0
        if self.keys is keys:
            return n
        d = torch.nonzero(self.keys[:n] != keys[:n])
        return int(d[0, 0]) if d.numel() else n


class KVView:
    """Natural-order raw fp8 views of a PagedPStore's KV sources (see the module docstring). ``max_rows``: {ratio: rows} of the
    persistent outputs (default: the pool's max context / r); ``step``: views are built in multiples of it (programs: one per
    piece size). TODO(D1): ``place`` (row-local as built; spread: broadcast to every mesh row; a cache across chunks).
    """

    def __init__(self, store, max_rows=None, step=4096, n_cores=64):
        ttnn = store.ttnn
        self.ttnn, self.store, self.step, self.n_cores = ttnn, store, int(step), int(n_cores)
        max_ctx = int(store.pool.max_pages) * PAGE_TOKENS
        max_rows = dict(max_rows or {r: max_ctx // r for r in (1, 2)})
        self.max_rows = {r: -(-int(v) // self.step) * self.step for r, v in max_rows.items()}
        self.out, self.ids, self._cur = {}, {}, {}
        for r, m in self.max_rows.items():
            self.out[r] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m, ROW_B]),
                store.pool.pool.dtype,
                ttnn.ROW_MAJOR_LAYOUT,
                store.md,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            self.ids[r] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, m]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, ttnn.DRAM_MEMORY_CONFIG
            )

    def build(self, layer, n):
        """The view of source ``layer``'s entries [0, n) of the bound user: (out [1, 1, max_rows, 512] on the user's mesh row,
        nb = the rows gathered). TODO(D1): placement."""
        st = self.store
        b = st._bound()
        r = SRC_RATIO[int(layer)]
        n = int(n)
        nb = max(self.step, -(-n // self.step) * self.step)
        assert nb <= self.max_rows[r], (n, nb, self.max_rows[r])
        tag = (b.user, int(layer), n)
        if self._cur.get(r) != tag:  # (one h2d of the whole id list, the user's mesh row only)
            per = torch.full((self.max_rows[r],), SKIP, dtype=torch.long)
            per[:nb] = view_rows(st._pages, layer, n, nb)
            host = st._host(mesh_rows_ids(per, st.rows, b.row), dims=(0, None))
            self.ttnn.copy_host_to_device_tensor(host, self.ids[r])
            self._cur[r] = tag
            st.stats["h2d"] += 1
        for c0 in range(0, nb, CALL_ROWS):
            gather_raw(st.pool.pool, self.ids[r], self.out[r], min(CALL_ROWS, nb - c0), c0=c0, n_cores=self.n_cores)
        return self.out[r], nb

    def free(self):
        for t in [*self.out.values(), *self.ids.values()]:
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self.out, self.ids = {}, {}


class KeyView:
    """rel7's keys of an owner layer in natural order (see the module docstring). ``all_gather(t, dim, axis)``: the process's
    gather over the mesh columns (axis 1; the shared CCL, never a second CCLManager: TODO(D1) owner). ``max_entries``: the
    largest view (the persistent natural-order id lists are per bucket of ``step`` entries, made before any capture).
    TODO(D1/G1): P's block-cyclic layout for the ring score."""

    def __init__(self, store, all_gather, max_entries, step=4096):
        ttnn = store.ttnn
        self.ttnn, self.store, self.all_gather = ttnn, store, all_gather
        self.cols = store.cols
        assert step % (32 * self.cols) == 0, (step, self.cols)
        self.step = int(step)
        self._ids = {}
        for nb in range(self.step, -(-int(max_entries) // self.step) * self.step + 1, self.step):
            nl = nb // self.cols
            self._ids[nb] = store._upload(key_natural_ids(nb, nl, self.cols), dims=(None, None))

    def _slice(self, t, u, rows):
        ttnn = self.ttnn
        return ttnn.slice(t, [u, 0, 0, 0], [u + 1, 1, rows, int(t.shape[-1])])

    def build(self, layer, n):
        """bfloat8_b TILE [1, 1, nb, 128]: the keys of owner ``layer``'s entries [0, n) for the bound user (rows past n: the
        slab's later rows / pad). The caller frees it."""
        ttnn, st = self.ttnn, self.store
        b = st._bound()
        ix = st.owners[int(layer)]
        u = b.user % st.U
        n = int(n)
        if not ix.cs:
            return self._slice(ix.k_cache, u, -(-n // 32) * 32)
        if ix.k_head is not None and n <= int(ix.n_head):
            return self._slice(ix.k_head, u, -(-n // 32) * 32)
        nb = -(-n // self.step) * self.step
        nl = nb // self.cols
        assert nl <= int(ix.k_cache.shape[2]) and nb in self._ids, (n, nb, nl)
        tmp = []
        loc = self._slice(ix.k_cache, u, nl)  # [1, 1, nl, 128] this column's slots
        g = self.all_gather(loc, 2, 1)  # [1, 1, cols nl, 128]: column c's slots at rows c nl ..
        tb = ttnn.typecast(g, ttnn.bfloat16)  # (bfp8 -> bf16: exact)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [self.cols * nl, int(ix.k_cache.shape[-1])])
        tmp += [loc, g, tb, rm, tab]
        emb = ttnn.embedding(self._ids[nb], tab, layout=ttnn.TILE_LAYOUT)  # [1, nb, 128] natural order
        out = ttnn.typecast(
            ttnn.reshape(emb, [1, 1, nb, int(ix.k_cache.shape[-1])]), ttnn.bfloat8_b
        )  # (exact: bfp8 values)
        tmp.append(emb)
        st._free(tmp, keep=(ix.k_cache, ix.k_head, out))
        return out

    def free(self):
        for t in self._ids.values():
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self._ids = {}


class KeyCache:
    """PONE_KEYVIEW=cache (F-S10 / perf-trace's rule 3: fixed shapes, nothing built after rel7's capture): per index owner a
    persistent natural-order key view ``buf[layer]`` [1, 1, E, 128] bfloat8_b TILE (rel7's key values, D3), allocated here,
    before any capture. E = the owner's whole slab (NL x cols entries) or ``max_entries[ratio]`` (a multiple of 32 x cols).

      append(layer, tiles, e0)  the store's key write (PagedPStore._key_ops, every chunk): the chunk's bfp8(fp4(k)) tiles in
                                natural order copied in at entry e0 (one raw tile copy, static ids, base = e0 / 32 x 4 tile
                                pages: one program per chunk size, warmed with the writes; under ST-T the base is a table word)
      load(layer, u)            a resume at h > 0 (rows written by earlier requests / decode): the view rebuilt from rel7's
                                column-sharded k_cache of local user u in ONE max-shape pass (slice the user's whole slab ->
                                gather over the row's columns -> bf16 -> ROW_MAJOR -> embedding over the static natural ids ->
                                bfp8 into ``buf``): one program set, built by warm(), eager at bind (outside the chunk traces)
      view(layer)               ``buf[layer]``: entries [0, n) are the request's keys (rows past n: stale / pad)

    The view is on every chip (the appends are replicated; a load is exact on the user's mesh row, the slab's row): where P
    reads it is D1's question (TODO(D1)). Column-sharded owners only (rel7's production key layout)."""

    def __init__(self, store, all_gather, max_entries=None):
        ttnn = store.ttnn
        self.ttnn, self.store, self.all_gather, self.cols = ttnn, store, all_gather, int(store.cols)
        self.buf, self.E, self.NL, self._load_ids, self._app_ids = {}, {}, {}, {}, {}
        unit = 32 * self.cols
        for layer, ix in store.owners.items():
            assert ix.cs, f"KeyCache: owner {layer} is not column-sharded"
            r = int(ix.ratio)
            NL = int(ix.k_cache.shape[2])
            full = NL * self.cols
            E = full if not max_entries or r not in max_entries else min(full, -(-int(max_entries[r]) // unit) * unit)
            self.E[layer], self.NL[layer] = E, NL
            self.buf[layer] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, E, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, store.md, ttnn.DRAM_MEMORY_CONFIG
            )
            self._load_ids[layer] = store._upload(key_natural_ids(E, NL, self.cols), dims=(None, None))
        for S in store.sizes:  # (the append's static tile ids: one table per chunk rows n = S / r)
            for r in sorted({int(ix.ratio) for ix in store.owners.values()}):
                n = int(S) // r
                if n not in self._app_ids:
                    nt = n // 32
                    self._app_ids[n] = store._upload(tile_row_ids(nt, 0, nt).reshape(1, -1), dims=(None, None))

    def view(self, layer):
        return self.buf[int(layer)]

    def append(self, layer, tiles, e0):
        """``tiles``: [1, 1, n, 128] bfloat8_b TILE, the chunk's keys in natural order from entry ``e0`` (rows past the chunk's
        complete groups zero: they land on later entries, rewritten before they are read)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        layer, e0, n = int(layer), int(e0), int(tiles.shape[-2])
        assert e0 % 32 == 0 and e0 + n <= self.E[layer], (layer, e0, n, self.E[layer])
        if ids_data():  # (PONE_STORE_IDS_DATA=1, trace-ready: the tile pages as device data, h2d in place, base 0)
            nt = n // 32
            ids = _data_ids(self, n, e0, lambda: tile_row_ids(nt, e0 // 32, nt).reshape(-1))
            row_copy_raw(
                self.buf[layer], tiles, ids, int(ids.shape[-1]), base_offset=0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE
            )
            return
        ids = self._app_ids[n]
        row_copy_raw(
            self.buf[layer],
            tiles,
            ids,
            int(ids.shape[-1]),
            base_offset=(e0 // 32) * TILES_W,
            dst_page_b=BFP8_TILE,
            row_b=BFP8_TILE,
        )

    def load(self, layer, u=None):
        """Rebuild owner ``layer``'s view from rel7's slab of local user ``u`` (default: the bound user's)."""
        ttnn, st = self.ttnn, self.store
        layer = int(layer)
        ix = st.owners[layer]
        u = st._bound().user % st.U if u is None else int(u)
        NL, E = self.NL[layer], self.E[layer]
        loc = ttnn.slice(ix.k_cache, [u, 0, 0, 0], [u + 1, 1, NL, KEY_DIM])  # [1, 1, NL, 128] this column's slots
        g = self.all_gather(loc, 2, 1)  # [1, 1, cols NL, 128]
        tb = ttnn.typecast(g, ttnn.bfloat16)  # (bfp8 -> bf16: exact)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [self.cols * NL, KEY_DIM])
        emb = ttnn.embedding(self._load_ids[layer], tab, layout=ttnn.TILE_LAYOUT)  # [1, E, 128] natural order
        ttnn.typecast(ttnn.reshape(emb, [1, 1, E, KEY_DIM]), ttnn.bfloat8_b, output_tensor=self.buf[layer])  # (exact)
        st._free([loc, g, tb, rm, tab, emb], keep=(ix.k_cache, ix.k_head, self.buf[layer]))
        return self.buf[layer]

    def warm(self):
        """Every program of the appends (each chunk size, zeros at entry 0) and of the load (each local user): before rel7's first
        capture (the view's contents are junk afterwards: a request appends from 0 or loads first)."""
        ttnn, st = self.ttnn, self.store
        for layer in self.buf:
            for n in sorted(self._app_ids):
                if n > self.E[layer]:
                    continue
                z = ttnn.zeros([1, 1, n, KEY_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=st.md)
                t = ttnn.typecast(z, ttnn.bfloat8_b)
                self.append(layer, t, 0)
                st._free([z, t], keep=(self.buf[layer],))
            for u in range(st.U):
                self.load(layer, u)

    def free(self):
        for t in [*self.buf.values(), *self._load_ids.values(), *self._app_ids.values()]:
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self.buf, self._load_ids, self._app_ids = {}, {}, {}


class KVCache:
    """D1 (a) (DECISIONS.md: a replicated view cache derived from the store): per KV source a persistent natural-order view
    ``buf[layer]`` [1, 1, E, 512] fp8_e4m3 ROW_MAJOR on EVERY chip (raw fp8 rows: D2, read by P's sparse_sdpa FP8_E4M3),
    allocated here before any capture; E = the source's entries at the pool's max context (or ``max_rows[ratio]``).

      append(layer, rows, e0)  the store's latent write (PagedPStore._write_latents_body, every chunk): the chunk's bf16 rows
                               (natural order, replicated: P's compressor output) converted by rel7's own conversion (the LUT
                               kernel, bit-exact with the pool's bytes) into entries [e0, e0 + n) on every chip: static ids
                               (0 .. n - 1), base e0 (one program per chunk size; under ST-T the base is a table word)
      view(layer)              ``buf[layer]``: entries [0, n) are the request's rows (rows past n: stale / pad)
      rebuild(layer)           a resume / user switch (write_from > 0): TODO(Phase B) — rows of the pool live on the user's mesh
                               row only (KVView.build); replicating them to the other rows needs a row -> mesh broadcast

    ``lut``: the store's 32 KiB conversion table (PagedPStore._lut, made when the pool is fp8)."""

    def __init__(self, store, max_rows=None):
        ttnn = store.ttnn
        assert store._lut is not None, "KVCache needs the store's fp8 LUT (an fp8_e4m3 pool)"
        self.ttnn, self.store = ttnn, store
        self._bcast = None  # (set_broadcast: the rebuild's gather over the mesh rows)
        self._bcast_out = None  # (set_broadcast_out: the same into a given output, for the captured piece)
        self._tr = None  # (PONE_STORE_REBUILD_TRACE: warm_rebuild_trace's persistent buffers + trace id)
        self.content = None  # (PONE_STORE_VIEW_PREFIX: ViewContent, kept by the store)
        max_ctx = int(store.pool.max_pages) * PAGE_TOKENS
        self.buf, self.E, self._ids = {}, {}, {}
        for L, r in SRC_RATIO.items():
            E = int((max_rows or {}).get(r, max_ctx // r))
            E = -(-E // 32) * 32
            self.E[L] = E
            self.buf[L] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, E, ROW_B]),
                store.pool.pool.dtype,
                ttnn.ROW_MAJOR_LAYOUT,
                store.md,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        for S in store.sizes:
            for r in sorted(set(SRC_RATIO.values())):
                n = int(S) // r
                if n not in self._ids:
                    self._ids[n] = store._upload(torch.arange(n, dtype=torch.int32).reshape(1, -1), dims=(None, None))

    def view(self, layer):
        return self.buf[int(layer)]

    def prepare(self, lo, hi, S):
        """pone wire (pb2): host, before a chunk of size ``S`` at [lo, hi) (PagedPStore._chunk_body): the append id tables made
        current (PONE_STORE_IDS_DATA=1: one h2d a ratio when the start moves), so append issues no h2d."""
        if not ids_data():
            return
        for r in sorted({int(SRC_RATIO[L]) for L in self.buf}):
            n, e0 = int(S) // r, int(lo) // r
            _data_ids(self, n, e0, lambda n=n, e0=e0: torch.arange(n) + e0)

    def append(self, layer, rows, e0):
        """``rows``: [1, 1, n, 512] bf16 ROW_MAJOR, the chunk's rows of source ``layer`` from entry ``e0`` (rows past the chunk's
        complete groups zero: they land on later entries, rewritten before they are read)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import scatter_lut

        layer, e0, n = int(layer), int(e0), int(rows.shape[-2])
        assert e0 + n <= self.E[layer], (layer, e0, n, self.E[layer])
        st = self.store
        if (
            ids_data()
        ):  # (PONE_STORE_IDS_DATA=1, trace-ready: the start as device data (ids e0 + i, h2d in place), base 0)
            ids = _cur_ids(self, n, e0)
            scatter_lut(self.buf[layer], rows, ids, st._lut, n_cores=st._scatter_cores(), base_offset=0)
            return
        scatter_lut(self.buf[layer], rows, self._ids[n], st._lut, n_cores=st._scatter_cores(), base_offset=e0)

    PIECE = 32768  # (rows a rebuild piece moves: one gather + one SP broadcast + one raw copy, fixed shapes)

    @staticmethod
    def prefix_unit():
        """PONE_STORE_VIEW_PREFIX: a kept prefix ends on this position grid (whole entries of every ratio; wire's 512)"""
        return 512

    def set_broadcast(self, all_gather_sp):
        """``all_gather_sp(t)``: the process's gather over the mesh rows (SP, dim 2; the shared CCL, never a second CCLManager)."""
        self._bcast = all_gather_sp

    def rebuild(self, layer, h, start=0):
        """A resume / user switch at h (the bound user's request starts at write_from = h): source ``layer``'s view of entries
        [start / r, h / r) (``start``: PONE_STORE_VIEW_PREFIX's kept prefix, default 0) rebuilt from the pool (rel7's bytes: the same as the appends wrote) and replicated to every mesh row, in pieces
        of PIECE rows: (1) the user's pool rows gathered on its mesh row (gather_raw: ids = the store's page translation, SKIP
        elsewhere) into a uint8 staging, (2) the staging gathered over the mesh rows (every chip: the rows' blocks in order), (3)
        the user's row's block raw-copied into the view at the piece's start. Every op has one shape (PIECE, the mesh): one
        program set, built by warm_rebuild() before rel7's capture; the tensors made here are freed before it returns.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        st = self.store
        assert self._bcast is not None, "KVCache.rebuild: set_broadcast(all_gather over the mesh rows) first"
        b = st._bound()
        layer = int(layer)
        r = SRC_RATIO[layer]
        E = int(h) // r
        assert E <= self.E[layer], (layer, h, self.E[layer])
        assert int(start) % r == 0, (layer, start)
        P, R = self.PIECE, int(st.rows)
        for c0 in range(int(start) // r, E, P):
            n = min(P, E - c0)
            per = torch.full((P,), SKIP, dtype=torch.long)
            per[:n] = view_rows(st._pages, layer, c0 + n, c0 + n)[c0 : c0 + n]
            ids = st._upload(mesh_rows_ids(per, R, b.row), dims=(0, None))
            cp = torch.full((R * P,), SKIP, dtype=torch.long)
            cp[b.row * P : b.row * P + n] = torch.arange(n)
            cids = st._upload(cp.reshape(1, -1).to(torch.int32), dims=(None, None))
            self._piece(layer, ids, cids, c0, b.row * P, row_copy_raw)
        return self.buf[layer]

    def _piece(self, layer, ids, cids, c0, src0, row_copy_raw):
        ttnn, st = self.ttnn, self.store
        P = self.PIECE
        stage = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, P, ROW_B]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, st.md, ttnn.DRAM_MEMORY_CONFIG
        )
        gather_raw(st.pool.pool, ids, stage, P, c0=0)
        g = self._bcast(stage)  # [1, 1, rows x P, 512] on every chip
        row_copy_raw(self.buf[layer], g, cids, P, c0=int(src0), base_offset=int(c0))
        st._free([stage, g, ids, cids], keep=(self.buf[layer], st.pool.pool))

    def rebuild_all(self, h, start=0):
        """PONE_STORE_REBUILD_BATCH=1: every source's view of entries [start / r, h / r) (``start``: PONE_STORE_VIEW_PREFIX's kept prefix)
        rebuilt at once: the sources' entry runs packed into
        staging pieces (sizes from ``rebuild_pieces()``, the smallest that holds what is left, else the largest), each piece ONE gather
        (gather_raw, n = the rows used) + ONE gather over the mesh rows + ONE copy_runs into every source's view (instead of 2 id
        uploads + 3 dispatches a source a PIECE of 32768 rows). The same view bytes as rebuild a source (G0). -> pieces.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import RUNS_MAX, copy_runs

        if rebuild_trace_on() and self._tr is not None:  # (lever 1: replays of the captured piece)
            return self._rebuild_all_traced(h, start)
        ttnn, st = self.ttnn, self.store
        _rb_begin(st)
        _rb_count(st, "rb_rebuild_all_untraced_kv")
        assert self._bcast is not None, "KVCache.rebuild_all: set_broadcast(all_gather over the mesh rows) first"
        b = st._bound()
        R = int(st.rows)
        layers = sorted(self.buf)
        dsts = [self.buf[L] for L in layers]
        todo = []  # (k, entry start, entries, pool rows)
        for k, L in enumerate(layers):
            r = SRC_RATIO[L]
            E, s = int(h) // r, int(start) // r
            assert E <= self.E[L] and s * r == int(start), (L, h, start, self.E[L])
            if E > s:
                todo.append([k, s, E, view_rows(st._pages, L, E, E)])
        sizes = rebuild_pieces(self.PIECE)
        pieces = 0
        while todo:
            left = sum(t[2] - t[1] for t in todo)
            P = next((p for p in sizes if p >= left), sizes[-1])
            per = torch.full((P,), SKIP, dtype=torch.long)
            runs, used = [], 0
            while todo and used < P and len(runs) < RUNS_MAX:
                k, e0, E, rows = todo[0]
                n = min(E - e0, P - used)
                per[used : used + n] = rows[e0 : e0 + n]
                runs.append((k, b.row * P + used, e0, n))
                used += n
                if e0 + n == E:
                    todo.pop(0)
                else:
                    todo[0][1] = e0 + n
            ids = st._upload(mesh_rows_ids(per, R, b.row), dims=(0, None))
            stage = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, P, ROW_B]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, st.md, ttnn.DRAM_MEMORY_CONFIG
            )
            gather_raw(st.pool.pool, ids, stage, used, c0=0, n_max=P)
            g = self._bcast(stage)  # [1, 1, rows x P, 512] on every chip
            copy_runs(dsts, g, runs, row_b=ROW_B)
            st._free([stage, g, ids], keep=(*dsts, st.pool.pool))
            pieces += 1
        return pieces

    def set_broadcast_out(self, all_gather_sp_out):
        """``all_gather_sp_out(t, out)``: the gather over the mesh rows into ``out`` (P's CCL with out=; the captured rebuild piece)."""
        self._bcast_out = all_gather_sp_out

    def trace_bytes_per_chip(self):
        if self._tr is None:
            return 0
        P, R = self._tr["P"], int(self.store.rows)
        return P * 4 + P * ROW_B * (1 + R) + (self._tr["runs"].shape[-1]) * 4

    def warm_rebuild_trace(self, P=None, capture=True):
        """PONE_STORE_REBUILD_TRACE=1 (lever 1): ONE captured rebuild piece of P rows (PONE_STORE_REBUILD_TRACE_PIECE, default 8192), its
        buffers persistent and allocated here (before rel7's first capture): the pool-row ids ([1, P] a chip, the user's row's; SKIP
        elsewhere), the staging, the mesh gather's output and copy_runs' device runs table. The piece runs eagerly once (every program
        built), then is captured; rebuild_all then fills the tables (two h2d) and replays it a piece. Size a chip: P x 512 B x
        (1 + mesh rows) (P 8192, 4 rows: 21 MB). ``capture=False`` (served boot, coordinator 12-04 g4e trackgate): buffers + the eager
        warm only; capture_rebuild_trace() captures later, after rel7's LAST capture (no program may be built after a capture).
        """
        import os

        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR, RUNS_MAX, runs_table

        ttnn, st = self.ttnn, self.store
        assert (
            self._bcast_out is not None
        ), "warm_rebuild_trace: set_broadcast_out(gather over the mesh rows into out) first"
        assert self._tr is None, "warm_rebuild_trace: captured already"
        P = int(P or os.environ.get("PONE_STORE_REBUILD_TRACE_PIECE", "8192"))
        R, dram = int(st.rows), ttnn.DRAM_MEMORY_CONFIG
        tr = dict(P=P)
        tr["ids"] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, P]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram)
        tr["stage"] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, P, ROW_B]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        tr["g"] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, R * P, ROW_B]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        tr["runs"] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HDR + 4 * RUNS_MAX]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        ttnn.copy_host_to_device_tensor(st._host(torch.full((R, P), SKIP, dtype=torch.long), dims=(0, None)), tr["ids"])
        ttnn.copy_host_to_device_tensor(st._host(runs_table([]), dims=(None, None)), tr["runs"])
        self._tr = tr
        self._tr_body()  # (eager: every program of the piece built; SKIP ids, no runs: nothing written to the views)
        if capture:
            self.capture_rebuild_trace()

    def capture_rebuild_trace(self):
        """the warmed piece captured (idempotent; nothing with PONE_STORE_REBUILD_CAPTURE=0). The served boot calls it after rel7's last
        capture: the piece's programs were built by warm_rebuild_trace, so the capture builds none and allocates nothing (KV: no ttnn
        op output). -> captures made"""
        ttnn, st, tr = self.ttnn, self.store, self._tr
        if tr is None or "tid" in tr or not rebuild_capture_on():
            return 0

        def cap():
            tid = ttnn.begin_trace_capture(st.md, cq_id=0)
            self._tr_body()
            ttnn.end_trace_capture(st.md, tid, cq_id=0)
            return tid

        tr["tid"] = _rb_call(st, "capture", cap)
        _register_kept(st, tr["tid"], [], sorted(self.buf))  # (route 4: the KV piece keeps nothing)
        _rb_captured(st, 1)
        return 1

    def _tr_body(self):
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_runs

        tr, st = self._tr, self.store
        gather_raw(st.pool.pool, tr["ids"], tr["stage"], tr["P"], c0=0, n_max=tr["P"])
        self._bcast_out(tr["stage"], tr["g"])  # [1, 1, rows x P, 512] on every chip
        copy_runs([self.buf[L] for L in sorted(self.buf)], tr["g"], [], row_b=ROW_B, runs_t=tr["runs"])

    def _rebuild_all_traced(self, h, start):
        """rebuild_all under PONE_STORE_REBUILD_TRACE=1: the same packing into pieces of the captured P rows; a piece = its pool-row ids
        and its runs (two h2d into the persistent tables) + one replay. The same view bytes as the eager rebuild_all (G0).
        """
        return sum(1 for _ in self.rebuild_iter(h, start))

    def rebuild_iter(self, h, start=0):
        """the traced rebuild a piece at a time (lever 4: the scheduler interleaves the pieces with D's replays): each next() enqueues
        one piece (two h2d + one replay)"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import RUNS_MAX, runs_table

        ttnn, st, tr = self.ttnn, self.store, self._tr
        b = st._bound()
        _rb_begin(st)
        P = tr["P"]
        tabs = self._prep_tables(h, start, st._pages, b.row) if prep_on() else None
        if tabs is None:
            ids_all, runs_all = _rb_call(st, "plan", self._plan_pieces, h, start, P, b.row)
            tabs = ((per, runs) for per, runs in zip(ids_all, runs_all))
        pieces = 0
        for t in tabs:
            if isinstance(t[1], list):  # (computed here: the host tensors now)
                per, runs = t
                ids_h = _rb_call(st, "host", st._host_rep, per.reshape(1, -1))
                runs_h = _rb_call(st, "host", st._host_rep, runs_table(runs, RUNS_MAX))
            else:  # (DSV41_PH_PREP: prepared host tensors of these exact pages)
                ids_h, runs_h = t
                _rb_count(st, "rb_pieces_prepared")
            _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, ids_h, tr["ids"])
            _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, runs_h, tr["runs"])
            if "tid" in tr:
                _rb_call(st, "exec", ttnn.execute_trace, st.md, tr["tid"], cq_id=0, blocking=False)
                _rb_count(st, "rb_pieces_replayed")
            else:  # (PONE_STORE_REBUILD_CAPTURE=0, or not captured yet (a warm-up bind before capture_rebuild_trace): the same ops eagerly)
                _rb_call(st, "eager", self._tr_body)
                st.stats["rebuild_eager_pieces"] = st.stats.get("rebuild_eager_pieces", 0) + 1
                _rb_count(st, "rb_pieces_eager")
            pieces += 1
            yield pieces

    def _prep_key(self, h, start, pages, mrow):
        """(DSV41_PH_PREP) the content key of a rebuild's piece tables: h, start, the piece size, the mesh row and the page ids the
        entries [start / r, h / r) of every source read (pool_row_ids reads pages [0, ceil(entries / per page)))"""
        need = 0
        for L in sorted(self.buf):
            r = SRC_RATIO[L]
            E = int(h) // r
            if E > int(start) // r:
                need = max(need, (E - 1) // (PAGE_TOKENS // r) + 1)
        pg = torch.as_tensor(pages, dtype=torch.long)[:need]
        return (int(h), int(start), int(self._tr["P"]), int(mrow), int(pg.numel()), pg.numpy().tobytes())

    def prep_rebuild(self, h, start, pages, mrow):
        """(DSV41_PH_PREP, host only: no device op, no store state) the host tensors of a rebuild of [start, h) reading ``pages`` on
        mesh row ``mrow``, kept under their content key; rebuild_iter replays them when its bind reads the same pages. -> pieces
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import RUNS_MAX, runs_table

        if self._tr is None:
            return 0
        st = self.store
        key = self._prep_key(h, start, pages, mrow)
        cache = self.__dict__.setdefault("_prep", {})
        if key in cache:
            return len(cache[key])
        ids_all, runs_all = self._plan_pieces(h, start, self._tr["P"], mrow, pages=pages)
        out = [
            (st._host_rep(per.reshape(1, -1)), st._host_rep(runs_table(runs, RUNS_MAX)))
            for per, runs in zip(ids_all, runs_all)
        ]
        _prep_put(cache, key, out)
        return len(out)

    def _prep_tables(self, h, start, pages, mrow):
        """the prepared host tensors of this rebuild, or None (not prepared: rebuild_iter computes them as before)"""
        cache = self.__dict__.get("_prep") or {}
        if not cache:
            return None
        return cache.get(self._prep_key(h, start, pages, mrow))

    def _plan_pieces(self, h, start, P, mrow, pages=None):
        """every piece of a traced rebuild at once (vectorized; option 1, coordinator 12-04): the sources' entries [start / r, h / r)
        concatenated in source order and cut every P rows (<= 4 sources: never RUNS_MAX runs a piece) -> (ids [pieces, P] int32, SKIP
        past the last entry; runs a piece [(k, mrow P + offset, e0, n)]): the same pieces as the eager packing. ``pages`` (default the
        bound user's): DSV41_PH_PREP's ahead-of-bind preparation"""
        st = self.store
        pages = st._pages if pages is None else torch.as_tensor(pages, dtype=torch.long)
        segs, off = [], 0
        for k, L in enumerate(sorted(self.buf)):
            r = SRC_RATIO[L]
            E, s = int(h) // r, int(start) // r
            assert E <= self.E[L] and s * r == int(start), (L, h, start, self.E[L])
            if E > s:
                segs.append((k, s, off, E - s, view_rows(pages, L, E, E)[s:E]))
                off += E - s
        if not off:
            return torch.empty(0, P, dtype=torch.int32), []
        n_p = -(-off // P)
        ids = torch.full((n_p * P,), SKIP, dtype=torch.int32)
        ids[:off] = torch.cat([g[4] for g in segs]).to(torch.int32)
        runs_all = [[] for _ in range(n_p)]
        for k, s, o, n, _ in segs:  # (source k's entries at flat offsets [o, o + n): a run in every piece it touches)
            for p_ in range(o // P, (o + n - 1) // P + 1):
                a, z = max(o, p_ * P), min(o + n, (p_ + 1) * P)
                runs_all[p_].append((k, int(mrow) * P + a - p_ * P, s + a - o, z - a))
        return ids.reshape(n_p, P), runs_all

    def free_trace(self):
        if self._tr is None:
            return
        if "tid" in self._tr:
            self.ttnn.release_trace(self.store.md, self._tr["tid"])
            _unregister_kept(self._tr["tid"])
        for k in ("ids", "stage", "g", "runs"):
            if self._tr[k].is_allocated():
                self.ttnn.deallocate(self._tr[k])
        self._tr = None

    def warm_rebuild_all(self):
        """rebuild_all's programs (one piece of every size, every id SKIP: nothing moves), before rel7's first capture."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_runs

        ttnn, st, R = self.ttnn, self.store, int(self.store.rows)
        dsts = [self.buf[L] for L in sorted(self.buf)]
        for P in rebuild_pieces(self.PIECE):
            ids = st._upload(torch.full((R, P), SKIP, dtype=torch.long), dims=(0, None))
            stage = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, P, ROW_B]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, st.md, ttnn.DRAM_MEMORY_CONFIG
            )
            gather_raw(st.pool.pool, ids, stage, P, c0=0, n_max=P)
            g = self._bcast(stage)
            copy_runs(dsts, g, [], row_b=ROW_B)
            st._free([stage, g, ids], keep=(*dsts, st.pool.pool))

    def warm_rebuild(self):
        """The rebuild's programs (one piece, every id SKIP: nothing moves), before rel7's first capture."""
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        st, P, R = self.store, self.PIECE, int(self.store.rows)
        for L in self.buf:
            ids = st._upload(torch.full((R, P), SKIP, dtype=torch.long), dims=(0, None))
            cids = st._upload(torch.full((1, R * P), SKIP, dtype=torch.int32), dims=(None, None))
            self._piece(L, ids, cids, 0, 0, row_copy_raw)
            break  # (the sources share the piece's shapes)

    def warm(self):
        """Every append program (each chunk size and ratio: zeros at entry 0) and, under PONE_STORE_LAT_ONCE, the pool copy from
        the view (copy_offs, the store's latx tables as warm() left them: all SKIP, nothing moves), before rel7's first capture.
        """
        ttnn, st = self.ttnn, self.store
        from models.demos.blackhole.deepseek_v41_flash.tt import p_store as _ps

        if _ps.lat_once():
            for (kind, r, S), t in st._ids.items():
                if kind == "latx":
                    L = next(x for x, rr in SRC_RATIO.items() if rr == r)
                    _ps.copy_offs(st.pool.pool, self.buf[L], t, int(S) // int(r), base=0, n_cores=st._scatter_cores())
        for L in self.buf:
            for n in sorted({int(S) // int(SRC_RATIO[L]) for S in st.sizes}):
                if n > self.E[L]:
                    continue
                z = ttnn.zeros([1, 1, n, ROW_B], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=st.md)
                if ids_data():  # (pone wire pb2: append reads a current table only)
                    _data_ids(self, n, 0, lambda n=n: torch.arange(n))
                self.append(L, z, 0)
                st._free([z], keep=(self.buf[L],))

    def free(self):
        self.free_trace()
        for t in [*self.buf.values(), *self._ids.values()]:
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self.buf, self._ids = {}, {}


def block_rows(e, chunk_grid: int, sp: int, ratio: int):
    """P's block-cyclic key layout (its served index keys, tt/compressor: tp_axis None, stripe = W = chunk_grid / sp): entry e
    (position p = e r) -> (SP row q, local row): q = (p mod S_g) div W, row = (p div S_g) W / r + (p mod W) / r. By POSITION:
    the same for any chunk split (sizes mixed within a request). ``e``: int64 tensor. -> (q, row) int64 tensors."""
    S, r = int(chunk_grid), int(ratio)
    W = S // int(sp)
    p = e * r
    return (p % S) // W, (p // S) * (W // r) + (p % W) // r


def block_tile_ids(e0: int, n: int, n_valid: int, chunk_grid: int, sp: int, ratio: int) -> torch.Tensor:
    """int64 [sp, n / 32 x 4]: for the chunk's natural tiles (tile row t = entries e0 + 32 t ..), mesh row q's destination tile page
    in the block-cyclic cache (tile row = local row / 32, x 4 + tile column), SKIP where the tile's entries are not on q or past
    n_valid. Needs e0 % 32 == 0 and W / r % 32 == 0 (a 32-entry block never straddles SP rows)."""
    S, r, sp = int(chunk_grid), int(ratio), int(sp)
    W = S // sp
    assert int(e0) % 32 == 0 and (W // r) % 32 == 0, (e0, W, r)
    nt = int(n) // 32
    out = torch.full((sp, nt, TILES_W), SKIP, dtype=torch.long)
    nvt = -(-max(0, int(n_valid)) // 32)  # (a tile with any valid entry: its later rows are zeros, rewritten later)
    if nvt:
        t = torch.arange(min(nt, nvt))
        q, row = block_rows(int(e0) + 32 * t, S, sp, r)
        pages = (row // 32)[:, None] * TILES_W + torch.arange(TILES_W)[None, :]
        for qq in range(sp):
            m = q == qq
            out[qq, t[m]] = pages[m]
    return out.reshape(sp, -1)


class BlockKeyCache:
    """ST2-P3 (coordinator 12-03: D1 (a) + D3; INDEX_K_SOURCE=store): per index owner a persistent [1, 1, crows, 128] bfloat8_b TILE
    key cache per chip in P's block-cyclic layout (``block_rows``: exactly P's served index keys, so P's ring score reads it as it
    is), holding rel7's key values bfp8(fp4(k)) (D3), allocated here before any capture. ``chunk_grid`` / ``max_seq``: P's model
    chunk (its W-block grid) and max_seq (crows = ceil(max_seq / S_g) W / r, P's own key rows).

      append(layer, tiles, e0)  the store's key write (PagedPStore._key_ops, every chunk, any size): the chunk's natural bfp8 tiles
                                placed by position: one raw tile copy through a mesh-sharded id table (device data, refreshed
                                per chunk); e0 % 32 != 0 (a start 32 mod 64 at ratio 2): TODO boundary-tile path (refused)
      view(layer)               ``buf[layer]`` (rows past the request's: stale)
      rebuild(layer)            a resume: TODO(Phase B), one gather from rel7's slab (row_gather_raw, 1088 B tile pages)
    """

    def __init__(self, store, chunk_grid, max_seq, sizes=None):
        ttnn = store.ttnn
        self.ttnn, self.store, self.S, self.sp = ttnn, store, int(chunk_grid), int(store.rows)
        self._g_tp = self._g_sp = None  # (set_gathers: the rebuild's gathers over the mesh columns / rows)
        self._g_tp_out = (
            self._g_sp_out
        ) = None  # (set_gathers_out: the same into given outputs, for the captured pieces)
        self._trs = (
            {}
        )  # (PONE_STORE_REBUILD_TRACE: an owner group (its layers) -> its captured piece's buffers + trace id)
        self._sel_host = {}  # (the traced rebuild's sel tables a (r, P, K, mesh row), host: uploaded once a bind)
        self.content = None  # (PONE_STORE_VIEW_PREFIX: ViewContent, kept by the store)
        self.W = self.S // self.sp
        self.buf, self.crows, self._ids, self._cur = {}, {}, {}, {}
        self._sel = (
            {}
        )  # (PONE_STORE_REBUILD_SEL: rebuild_all's sel tables a (r, P, K, mesh row), made by warm_rebuild_all)
        rs = sorted({int(ix.ratio) for ix in store.owners.values()})
        for layer, ix in store.owners.items():
            r = int(ix.ratio)
            crows = -(-int(max_seq) // self.S) * self.W // r
            self.crows[layer] = crows
            self.buf[layer] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, crows, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, store.md, ttnn.DRAM_MEMORY_CONFIG
            )
        for S in sorted(set(int(s) for s in (sizes or store.sizes))):  # (one id table a chunk rows n: S / r)
            for r in rs:
                n = S // r
                if n % 32 == 0 and n not in self._ids:
                    self._ids[n] = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, n // 32 * TILES_W]),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                        store.md,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )

    def view(self, layer):
        return self.buf[int(layer)]

    def prepare(self, lo, hi, S):
        """pone wire (pb2): host, before a chunk of size ``S`` at [lo, hi) (PagedPStore._chunk_body): each owner ratio's append id
        table made current (one h2d when the tag moves), so append issues no h2d (a captured append bakes no write, a replay
        reads this chunk's ids). A start off a tile row is left to append's refusal."""
        b = self.store._bound()
        for r in sorted({int(ix.ratio) for ix in self.store.owners.values()}):
            n, e0 = int(S) // r, int(lo) // r
            if n not in self._ids or e0 % 32:
                continue
            nv = int(hi) // r - e0
            tag = (b.user, r, e0, n, nv)
            if self._cur.get(n) != tag:
                host = block_tile_ids(e0, n, nv, self.S, self.sp, r)
                self.ttnn.copy_host_to_device_tensor(self.store._host(host, dims=(0, None)), self._ids[n])
                self._cur[n] = tag
                self.store.stats["h2d"] += 1

    def append(self, layer, tiles, e0, n_valid=None):
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        layer, e0, n = int(layer), int(e0), int(tiles.shape[-2])
        r = int(self.store.owners[layer].ratio)
        if e0 % 32:
            raise NotImplementedError(
                f"BlockKeyCache: a chunk starting at entry {e0} (not a tile row: a start 32 mod 64 at ratio 2) needs the "
                "boundary-tile path (TODO, agreed with wire before G3)"
            )
        b = self.store._bound()
        nv = n if n_valid is None else int(n_valid)
        tag = (b.user, r, e0, n, nv)
        ids = self._ids[n]
        # (pone wire pb2: never an h2d here: prepare() made the table current before the chunk; see p_views._cur_ids)
        assert self._cur.get(n) == tag, (
            f"BlockKeyCache.append {tag}: id table not current (holds {self._cur.get(n)}); "
            "the store's chunk() must run prepare() before the chunk"
        )
        row_copy_raw(
            self.buf[layer], tiles, ids, int(ids.shape[-1]), base_offset=0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE
        )

    def set_gathers(self, all_gather_tp, all_gather_sp):
        """The process's gathers over the mesh columns (TP) and rows (SP), dim 2 (the shared CCL, never a second CCLManager)."""
        self._g_tp, self._g_sp = all_gather_tp, all_gather_sp

    def _start_unit(self, r):
        """entries a rebuild may start at (a multiple of): whole chunk periods (S_g / r), whole tile rows of every column's slots and
        of every SP row's local rows, whole 4-tile-row page groups (rebuild_all's staging)"""
        import math

        cols, rows = int(self.store.cols), int(self.store.rows)
        return math.lcm(32 * cols, 32 * rows, self.S // int(r), 128 * cols)

    def prefix_unit(self):
        """PONE_STORE_VIEW_PREFIX: a kept prefix ends on this position grid (every owner ratio's start unit, in positions)"""
        import math

        return math.lcm(*[int(r) * self._start_unit(r) for r in {int(ix.ratio) for ix in self.store.owners.values()}])

    def _piece_rows(self, r):
        """entries a rebuild piece moves: a multiple of 32 x cols (whole tile rows of every column's slots) and of S_g / r (whole
        chunk periods: every SP row then gets P / sp entries at consecutive local rows)."""
        import math

        unit = math.lcm(32 * int(self.store.cols), self.S // int(r))
        return unit * max(1, 25600 // unit)

    def _piece_ids(self, r, P, mrow):
        """int64 [sp, P / sp]: for SP row q, the rows of the piece's broadcast table ([sp x P, 128], mesh row m's gathered columns
        at m P: column c's slots at c P / cols) holding q's entries in local-row order (the user's mesh row's block)."""
        cols = int(self.store.cols)
        e = torch.arange(P)
        q, row = block_rows(e, self.S, self.sp, int(r))
        src = int(mrow) * P + (e % cols) * (P // cols) + e // cols
        out = torch.empty(self.sp, P // self.sp, dtype=torch.long)
        for qq in range(self.sp):
            m = q == qq
            out[qq] = src[m][torch.argsort(row[m])]
        return out

    def rebuild(self, layer, h, start=0):
        """A resume / user switch at h: owner ``layer``'s block cache for entries [start / r, h / r) (``start``: PONE_STORE_VIEW_PREFIX's
        kept prefix, default 0) rebuilt from rel7's column-sharded key
        slab of the bound user (entry e on column e % cols at slot e // cols; rel7's values bfp8(fp4(k)), as the appends wrote them),
        in pieces of whole chunk periods: (1) each column's slots of the piece gathered as raw tile pages on the user's mesh row,
        (2) gathered over the columns, (3) over the mesh rows (every chip: the user's row's block), (4) every SP row picks its entries
        in local-row order (bf16 rows, one embedding through a mesh-sharded id table) and (5) writes them as bfp8 tiles at its local
        rows (one raw tile copy, base = the piece's first local tile row). Fixed shapes per owner ratio; tensors freed before it
        returns; programs built by warm_rebuild()."""
        st = self.store
        assert self._g_sp is not None, "BlockKeyCache.rebuild: set_gathers(over the columns, over the rows) first"
        b = st._bound()
        layer = int(layer)
        ix = st.owners[layer]
        assert ix.cs, "BlockKeyCache.rebuild: column-sharded key slabs only (rel7's production layout)"
        r, u = int(ix.ratio), b.user % st.U
        E, s = int(h) // r, int(start) // r
        assert s * r == int(start) and s % self._start_unit(r) == 0, (layer, start, self._start_unit(r))
        if E <= s:
            return self.buf[layer]
        P = self._piece_rows(r)
        sel = st._upload(self._piece_ids(r, P, b.row), dims=(0, None))
        for c0 in range(s, E, P):
            self._key_piece(layer, ix, u, c0, P, sel, b.row)
        st._free([sel], keep=(self.buf[layer],))
        return self.buf[layer]

    def _key_piece(self, layer, ix, u, c0, P, sel, mrow, warm=False):
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        ttnn, st = self.ttnn, self.store
        cols, R = int(st.cols), int(st.rows)
        NL = int(ix.k_cache.shape[2])
        nt = P // cols // 32  # (tile rows of a column's slots in the piece)
        pages = torch.full((R, nt * TILES_W), SKIP, dtype=torch.long)
        if not warm:  # (the user's slab only: a last piece past its slots reads nothing there)
            t0 = (u * NL + c0 // cols) // 32
            ntv = max(0, min(nt, NL // 32 - (c0 // cols) // 32))
            pv = ((t0 + torch.arange(nt))[:, None] * TILES_W + torch.arange(TILES_W)[None, :]).reshape(-1)
            pages[mrow, : ntv * TILES_W] = pv[: ntv * TILES_W]
        pids = st._upload(pages, dims=(0, None))
        stage = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, P // cols, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, st.md, ttnn.DRAM_MEMORY_CONFIG
        )
        gather_raw(ix.k_cache, pids, stage, nt * TILES_W, c0=0, row_b=BFP8_TILE)
        gt = self._g_tp(stage)  # [1, 1, P, 128]: column c's slots at c P / cols
        gs = self._g_sp(gt)  # [1, 1, sp P, 128]: mesh row m's block at m P
        tb = ttnn.typecast(gs, ttnn.bfloat16)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [R * P, KEY_DIM])
        emb = ttnn.embedding(
            sel, tab, layout=ttnn.TILE_LAYOUT
        )  # [1, P / sp, 128]: this SP row's entries, local-row order
        k8 = ttnn.typecast(ttnn.reshape(emb, [1, 1, P // R, KEY_DIM]), ttnn.bfloat8_b)
        n_out = P // R // 32 * TILES_W
        # (the piece's local rows start at c0 / sp; pages past the cache's rows: SKIP)
        cids = torch.full((1, n_out), SKIP, dtype=torch.long)
        if not warm:
            dst = (c0 // R) // 32 * TILES_W + torch.arange(n_out)
            ok = dst < self.crows[layer] // 32 * TILES_W
            cids[0, ok] = dst[ok]
        cid = st._upload(cids.to(torch.int32), dims=(None, None))
        row_copy_raw(self.buf[layer], k8, cid, n_out, base_offset=0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE)
        st._free([pids, stage, gt, gs, tb, rm, tab, emb, k8, cid], keep=(self.buf[layer], ix.k_cache, sel))

    # ---- PONE_STORE_REBUILD_BATCH=1: the owners of a ratio rebuilt together, pieces sized to what is left
    @staticmethod
    def sel_cache_on():
        """PONE_STORE_REBUILD_SEL=1 (coordinator 12-04, step 0; default off): rebuild_all's selection tables (a pure function of the ratio,
        piece size, group size and the user's mesh row; ~2.5-5 ms of host torch a piece at 512k, g1_rbtime [M]) precomputed at
        warm_rebuild_all for every shape and mesh row, persistent (KiB a chip), instead of computed and uploaded every piece
        """
        import os

        return os.environ.get("PONE_STORE_REBUILD_SEL", "0") == "1"

    def sel_bytes_per_chip(self):
        return sum(int(t.shape[-1]) * 4 for t in self._sel.values())

    def _key_sizes(self, r):
        """the piece sizes (entries) for ratio r: PONE_STORE_REBUILD_KEY_PIECES (default "5120,10240,25600"), each rounded up to the unit
        of _piece_rows (whole tile rows of every column, whole chunk periods) and of 128 x cols"""
        import math
        import os

        # (+ whole groups of 4 tile rows a column: an owner's page block in the shared staging starts at a multiple of 16 pages, the
        # gather's c0 alignment)
        unit = math.lcm(32 * int(self.store.cols), self.S // int(r), 128 * int(self.store.cols))
        v = os.environ.get("PONE_STORE_REBUILD_KEY_PIECES", "5120,10240,25600")
        return sorted({-(-int(x) // unit) * unit for x in v.split(",") if x})

    def _by_ratio(self):
        out = {}
        for L in sorted(self.buf):
            out.setdefault(int(self.store.owners[L].ratio), []).append(L)
        return sorted(out.items())

    @staticmethod
    def _key_cap():
        """PONE_STORE_REBUILD_KEY_CAP (entries, default 51200): owners x piece entries of one group piece (its transient mesh gathers
        scale with it); a ratio's owners go in groups of max(1, cap / the request's first piece)"""
        import os

        return int(os.environ.get("PONE_STORE_REBUILD_KEY_CAP", "51200"))

    def _sel_multi(self, r, P, K, mrow):
        """int64 [sp, K P / sp]: _piece_ids for K owners gathered together (owner k's column-c slots at c K P / cols + k P / cols of mesh
        row m's block m K P), each SP row's entries owner after owner in local-row order"""
        cols = int(self.store.cols)
        e = torch.arange(P)
        q, row = block_rows(e, self.S, self.sp, int(r))
        out = torch.empty(self.sp, K * (P // self.sp), dtype=torch.long)
        for k in range(K):
            src = int(mrow) * K * P + (e % cols) * (K * P // cols) + k * (P // cols) + e // cols
            for qq in range(self.sp):
                m = q == qq
                out[qq, k * (P // self.sp) : (k + 1) * (P // self.sp)] = src[m][torch.argsort(row[m])]
        return out

    def rebuild_all(self, h, start=0):
        """PONE_STORE_REBUILD_BATCH=1: every owner's block cache for entries [start / r, h / r) (``start``: PONE_STORE_VIEW_PREFIX's kept
        prefix) rebuilt, the owners of a ratio TOGETHER (one page-id
        upload, one gather a source into one staging, the two mesh gathers, one typecast / layout / embedding, one copy_multi into every
        owner's cache) in pieces sized to what is left (_key_sizes), instead of all of that a owner a 25600-entry piece. The same cache
        rows < h / r as rebuild an owner (G0). -> pieces."""
        if rebuild_trace_on() and self._trs:  # (lever 1: replays of the captured group pieces)
            return self._rebuild_all_traced(h, start)
        st = self.store
        _rb_begin(st)
        _rb_count(st, "rb_rebuild_all_untraced_keys")
        assert self._g_sp is not None, "BlockKeyCache.rebuild_all: set_gathers(over the columns, over the rows) first"
        b = st._bound()
        u = b.user % st.U
        pieces = 0
        for r, Ls_all in self._by_ratio():
            E, s = int(h) // r, int(start) // r
            assert s * r == int(start) and s % self._start_unit(r) == 0, (r, start, self._start_unit(r))
            if E <= s:
                continue
            sizes = self._key_sizes(r)
            k = max(1, self._key_cap() // next((p for p in sizes if p >= E - s), sizes[-1]))
            for i in range(0, len(Ls_all), k):
                c0 = s
                while c0 < E:
                    P = next((p for p in sizes if p >= E - c0), sizes[-1])
                    self._key_piece_multi(Ls_all[i : i + k], r, u, c0, P, b.row)
                    c0 += P
                    pieces += 1
        return pieces

    def _pids_host(self, Ls, u, c0, P, mrow, warm=False):
        """int64 [rows, K x npg]: a group piece's slab tile pages (the user's mesh row; SKIP elsewhere and past its slots)"""
        st = self.store
        cols, R, K = int(st.cols), int(st.rows), len(Ls)
        NL = int(st.owners[Ls[0]].k_cache.shape[2])
        nt = P // cols // 32
        npg = nt * TILES_W  # (tile pages of a column's slots of one owner in the piece)
        pages = torch.full((R, K * npg), SKIP, dtype=torch.long)
        if not warm:
            t0 = (u * NL + c0 // cols) // 32
            ntv = max(0, min(nt, NL // 32 - (c0 // cols) // 32))
            pv = ((t0 + torch.arange(nt))[:, None] * TILES_W + torch.arange(TILES_W)[None, :]).reshape(-1)
            for k in range(K):  # (the owners of a ratio share the slab layout: the same pages, another source)
                pages[mrow, k * npg : k * npg + ntv * TILES_W] = pv[: ntv * TILES_W]
        return pages

    def _cid_host(self, Ls, c0, P, warm=False):
        """int32 [1, HDR + 2 K n_out]: copy_multi's table of a group piece (the k8 tiles in order -> each owner's cache tile pages of
        the piece's local rows; SKIP past the cache)"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR

        R, K = int(self.store.rows), len(Ls)
        n_out = P // R // 32 * TILES_W
        sids = torch.arange(K * n_out)
        dids = torch.full((K * n_out,), SKIP, dtype=torch.long)
        if not warm:
            dst = (c0 // R) // 32 * TILES_W + torch.arange(n_out)
            ok = dst < self.crows[Ls[0]] // 32 * TILES_W
            for k in range(K):
                dids[k * n_out : (k + 1) * n_out] = torch.where(ok, dst, torch.full_like(dst, SKIP))
        return torch.cat([torch.zeros(HDR, dtype=torch.long), sids, dids]).reshape(1, -1).to(torch.int32)

    def _key_piece_multi(self, Ls, r, u, c0, P, mrow, warm=False):
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_multi

        ttnn, st = self.ttnn, self.store
        cols, R = int(st.cols), int(st.rows)
        K = len(Ls)
        ixs = [st.owners[L] for L in Ls]
        npg = P // cols // 32 * TILES_W
        pids = st._upload(self._pids_host(Ls, u, c0, P, mrow, warm), dims=(0, None))
        stage = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, K * P // cols, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, st.md, ttnn.DRAM_MEMORY_CONFIG
        )
        for k, ix in enumerate(ixs):
            gather_raw(ix.k_cache, pids, stage, npg, c0=k * npg, n_max=K * npg, row_b=BFP8_TILE)
        gt = self._g_tp(stage)  # [1, 1, K P, 128]: column c's block at c K P / cols, owner k's slots at + k P / cols
        gs = self._g_sp(gt)  # [1, 1, sp K P, 128]: mesh row m's block at m K P
        tb = ttnn.typecast(gs, ttnn.bfloat16)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [R * K * P, KEY_DIM])
        sel = self._sel.get((int(r), int(P), K, int(mrow))) if self.sel_cache_on() else None
        own = sel is None  # (a table made for this piece, freed with it; a precomputed one is kept)
        if own:
            sel = st._upload(
                torch.zeros(self.sp, K * (P // self.sp), dtype=torch.long) if warm else self._sel_multi(r, P, K, mrow),
                dims=(0, None),
            )
        emb = ttnn.embedding(
            sel, tab, layout=ttnn.TILE_LAYOUT
        )  # [1, K P / sp, 128]: owner after owner, local-row order
        k8 = ttnn.typecast(ttnn.reshape(emb, [1, 1, K * P // R, KEY_DIM]), ttnn.bfloat8_b)
        n_out = P // R // 32 * TILES_W
        cid = st._upload(self._cid_host(Ls, c0, P, warm), dims=(None, None))
        copy_multi([self.buf[L] for L in Ls], k8, cid, n_out, base=0, n_cores=64, row_b=BFP8_TILE)
        st._free(
            [pids, stage, gt, gs, tb, rm, tab, emb, k8, cid] + ([sel] if own else []),
            keep=tuple(self.buf[L] for L in Ls) + tuple(ix.k_cache for ix in ixs) + (() if own else (sel,)),
        )

    def set_gathers_out(self, all_gather_tp_out, all_gather_sp_out):
        """``(t, out)`` gathers over the mesh columns (TP) and rows (SP) into ``out`` (P's CCL with out=; the captured pieces)."""
        self._g_tp_out, self._g_sp_out = all_gather_tp_out, all_gather_sp_out

    def _trace_key_piece(self, r):
        """PONE_STORE_REBUILD_TRACE_KEY_PIECE (entries, rounded up to the ratio's unit; default the smallest key piece size): the captured
        group piece's size"""
        import math
        import os

        v = os.environ.get("PONE_STORE_REBUILD_TRACE_KEY_PIECE")
        if not v:
            return self._key_sizes(r)[0]
        u = math.lcm(32 * int(self.store.cols), self.S // int(r), 128 * int(self.store.cols))
        return -(-int(v) // u) * u

    def trace_bytes_per_chip(self):
        """the captured pieces' persistent bytes a chip (bfp8 1088 B a 1024-value tile; bf16 2 B; uint32 4 B; a reshape's view counted)"""
        import math

        ttnn, n = self.ttnn, 0
        for tr in self._trs.values():
            for t in [tr[k] for k in ("pids", "sel", "cid", "stage", "gt", "gs", "sbase") if k in tr] + tr["keep"]:
                v = math.prod(int(x) for x in t.shape)
                n += v * 2 if t.dtype == ttnn.bfloat16 else v * 4 if t.dtype == ttnn.uint32 else v * 1088 // 1024
        return n

    def warm_rebuild_trace(self, capture=True):
        """PONE_STORE_REBUILD_TRACE=1 (lever 1): ONE captured group piece per owner group of rebuild_all (a ratio's owners, cap'd groups)
        at P entries an owner (_trace_key_piece), its buffers persistent and allocated here (before rel7's first capture): the slab
        page ids (pids [1, K npg] a chip), the selection table (sel: the bind's mesh row's, h2d once a bind), copy_multi's table
        (cid), the staging and both gathers' outputs, and the captured ttnn ops' outputs (bf16 typecast, untilize, embedding, bfp8
        typecast: kept for the trace's life). Each piece runs eagerly once (programs), then is captured. ``capture=False`` (served
        boot, coordinator 12-04 g4e trackgate): buffers + the eager warm only; capture_rebuild_trace() captures after rel7's LAST
        capture (no program may be built after a capture)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR

        ttnn, st = self.ttnn, self.store
        assert self._g_tp_out is not None and self._g_sp_out is not None, "warm_rebuild_trace: set_gathers_out first"
        cols, R, dram = int(st.cols), int(st.rows), ttnn.DRAM_MEMORY_CONFIG
        for r, Ls_all in self._by_ratio():
            P = self._trace_key_piece(r)
            k = max(1, self._key_cap() // P)
            for i in range(0, len(Ls_all), k):
                Ls = tuple(Ls_all[i : i + k])
                if Ls in self._trs:
                    continue
                K = len(Ls)
                npg = P // cols // 32 * TILES_W
                n_out = P // R // 32 * TILES_W
                loc = rebuild_keys_localsel_on()
                tr = dict(r=int(r), P=P, K=K, Ls=Ls, keep=[], loc=loc)
                tr["pids"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, K * npg]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
                )
                # (lever 3: sel = every SP row's block of the local K P entries, constant; else the bind's mesh row's block)
                tr["sel"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, K * P if loc else K * (P // self.sp)]),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    st.md,
                    dram,
                )
                if loc:  # (copy_multi's per-chip source base: block (the bind's mesh row, this chip's row); h2d a bind)
                    tr["sbase"] = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
                    )
                tr["cid"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, HDR + 2 * K * n_out]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
                )
                tr["stage"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, K * P // cols, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, st.md, dram
                )
                tr["gt"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, K * P, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, st.md, dram
                )
                tr["gs"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, R * K * P, KEY_DIM]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, st.md, dram
                )
                ttnn.copy_host_to_device_tensor(
                    st._host(self._pids_host(Ls, 0, 0, P, 0, warm=True), dims=(0, None)), tr["pids"]
                )
                ttnn.copy_host_to_device_tensor(
                    st._host(self._cid_host(Ls, 0, P, warm=True), dims=(None, None)), tr["cid"]
                )
                if loc:
                    ttnn.copy_host_to_device_tensor(st._host_rep(self._sel_multi(r, P, K, 0).reshape(1, -1)), tr["sel"])
                    ttnn.copy_host_to_device_tensor(st._host_rep(torch.zeros(1, 16, dtype=torch.long)), tr["sbase"])
                else:
                    z = torch.zeros(self.sp, K * (P // self.sp), dtype=torch.long)
                    ttnn.copy_host_to_device_tensor(st._host(z, dims=(0, None)), tr["sel"])
                # (eager: every program built; SKIP pages / page ids: nothing written to the caches)
                st._free(self._tr_body(tr), keep=())
                self._trs[Ls] = tr
        if capture:
            self.capture_rebuild_trace()

    def capture_rebuild_trace(self):
        """every warmed group piece captured (idempotent; nothing with PONE_STORE_REBUILD_CAPTURE=0). The served boot calls it after
        rel7's last capture: the programs were built by warm_rebuild_trace, so the captures build none; their ttnn ops' outputs (kept
        for the traces' life) are the only allocations. -> captures made"""
        ttnn, st, n = self.ttnn, self.store, 0
        if not rebuild_capture_on():
            return 0
        for tr in self._trs.values():
            if "tid" in tr:
                continue

            def cap(tr=tr):
                tid = ttnn.begin_trace_capture(st.md, cq_id=0)
                tr["keep"] = self._tr_body(tr)
                ttnn.end_trace_capture(st.md, tid, cq_id=0)
                return tid

            tr["tid"] = _rb_call(st, "capture", cap)
            # (route 4: the ttnn ops' outputs this capture allocated and keeps, for the served gate's exemption)
            names = (
                "keys tb",
                "keys rm",
                "keys rm",
                "keys emb",
                "keys emb",
                "keys k8",
            )  # (tb, rm, tab = rm's view, emb, e4, k8)
            _register_kept(st, tr["tid"], list(zip(names, tr["keep"])), tr["Ls"])
            n += 1
        _rb_captured(st, n)
        return n

    def _tr_body(self, tr):
        """one group piece on the persistent buffers; -> the ttnn ops' new outputs (the caller frees them after the eager run and
        keeps them after the capture)"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_multi

        ttnn, st = self.ttnn, self.store
        cols, R = int(st.cols), int(st.rows)
        P, K, Ls = tr["P"], tr["K"], tr["Ls"]
        npg = P // cols // 32 * TILES_W
        n_out = P // R // 32 * TILES_W
        for k, L in enumerate(Ls):
            gather_raw(st.owners[L].k_cache, tr["pids"], tr["stage"], npg, c0=k * npg, n_max=K * npg, row_b=BFP8_TILE)
        self._g_tp_out(tr["stage"], tr["gt"])  # [1, 1, K P, 128]: column c's block at c K P / cols
        if tr.get(
            "loc"
        ):  # (lever 3: select first, on this mesh row's K P entries; then the SP gather of the selected bfp8 tiles)
            tb = ttnn.typecast(tr["gt"], ttnn.bfloat16)
            rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
            tab = ttnn.reshape(rm, [K * P, KEY_DIM])
            emb = ttnn.embedding(
                tr["sel"], tab, layout=ttnn.TILE_LAYOUT
            )  # [1, K P, 128]: SP row q's block at q K P / sp
            e4 = ttnn.reshape(emb, [1, 1, K * P, KEY_DIM])
            k8 = ttnn.typecast(e4, ttnn.bfloat8_b)
            self._g_sp_out(k8, tr["gs"])  # [1, 1, sp K P, 128]: mesh row m's blocks at m K P
            # (chip of row q: tiles from (the bind's row b) K P + q K P / sp = sbase (b sp + q) K n_out tile pages)
            copy_multi(
                [self.buf[L] for L in Ls],
                tr["gs"],
                tr["cid"],
                n_out,
                base=0,
                n_cores=64,
                row_b=BFP8_TILE,
                sbase=tr["sbase"],
            )
            return [tb, rm, tab, emb, e4, k8]
        self._g_sp_out(tr["gt"], tr["gs"])  # [1, 1, sp K P, 128]: mesh row m's block at m K P
        tb = ttnn.typecast(tr["gs"], ttnn.bfloat16)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [R * K * P, KEY_DIM])
        emb = ttnn.embedding(
            tr["sel"], tab, layout=ttnn.TILE_LAYOUT
        )  # [1, K P / sp, 128]: owner after owner, local-row order
        e4 = ttnn.reshape(emb, [1, 1, K * P // R, KEY_DIM])
        k8 = ttnn.typecast(e4, ttnn.bfloat8_b)
        copy_multi([self.buf[L] for L in Ls], k8, tr["cid"], n_out, base=0, n_cores=64, row_b=BFP8_TILE)
        return [tb, rm, tab, emb, e4, k8]

    def _rebuild_all_traced(self, h, start):
        """rebuild_all under PONE_STORE_REBUILD_TRACE=1: a group's sel table of the bind's mesh row uploaded once, then a piece = its
        slab page ids + its copy table (two h2d into the persistent tables) + one replay. The same cache rows < h / r as the eager
        rebuild_all (G0)."""
        return sum(1 for _ in self.rebuild_iter(h, start))

    def rebuild_iter(self, h, start=0):
        """the traced rebuild a piece at a time (lever 4): each next() enqueues one group piece (its sel first when the group starts)"""
        ttnn, st = self.ttnn, self.store
        b = st._bound()
        _rb_begin(st)
        u, mrow = b.user % st.U, b.row
        pieces = 0
        for Ls, tr in self._trs.items():
            r, P, K = tr["r"], tr["P"], tr["K"]
            E, s = int(h) // r, int(start) // r
            assert s * r == int(start) and s % self._start_unit(r) == 0, (r, start, self._start_unit(r))
            if E <= s:
                continue
            if tr.get(
                "loc"
            ):  # (lever 3: the sel is constant; the source base of block (the bind's row, the chip's row) a bind)
                sb_h = _rb_call(st, "host", st._host, self._sbase_host(K, P, mrow), dims=(0, None))
                _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, sb_h, tr["sbase"])
            else:
                sk = (r, P, K, int(mrow))
                if sk not in self._sel_host:
                    self._sel_host[sk] = self._sel_multi(r, P, K, mrow)
                sel_h = _rb_call(st, "host", st._host, self._sel_host[sk], dims=(0, None))
                _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, sel_h, tr["sel"])
            pk = (tuple(Ls), int(u), int(s), int(E), int(P))
            prepped = (self.__dict__.get("_prep") or {}).get(pk) if prep_on() else None
            if prepped is None:
                pids_all, cid_all = _rb_call(st, "plan", self._plan_key_pieces, Ls, u, s, E, P)
                tabs = zip(pids_all, cid_all)
            else:  # (DSV41_PH_PREP: the prepared host tensors of this user's key slots; a pure function of the key)
                tabs = prepped
            for pids, cid in tabs:
                if prepped is None:
                    pids_h = _rb_call(st, "host", st._host_rep, pids.reshape(1, -1))
                    cid_h = _rb_call(st, "host", st._host_rep, cid.reshape(1, -1))
                else:
                    pids_h, cid_h = pids, cid
                    _rb_count(st, "rb_pieces_prepared")
                _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, pids_h, tr["pids"])
                _rb_call(st, "h2d", ttnn.copy_host_to_device_tensor, cid_h, tr["cid"])
                if "tid" in tr:
                    _rb_call(st, "exec", ttnn.execute_trace, st.md, tr["tid"], cq_id=0, blocking=False)
                    _rb_count(st, "rb_pieces_replayed")
                else:  # (PONE_STORE_REBUILD_CAPTURE=0, or not captured yet (a warm-up bind before capture_rebuild_trace): eagerly, freed)
                    _rb_call(st, "eager", lambda: st._free(self._tr_body(tr), keep=()))
                    st.stats["rebuild_eager_pieces"] = st.stats.get("rebuild_eager_pieces", 0) + 1
                    _rb_count(st, "rb_pieces_eager")
                pieces += 1
                yield pieces

    def _sbase_host(self, K, P, mrow):
        """int64 [sp, 16]: lever 3's per-chip source base (word 0) for SP row q: the gathered tile pages of block (mesh row mrow,
        row q) = (mrow sp + q) K n_out"""
        R = int(self.store.rows)
        n_out = P // R // 32 * TILES_W
        out = torch.zeros(R, 16, dtype=torch.long)
        out[:, 0] = (int(mrow) * R + torch.arange(R)) * int(K) * n_out
        return out

    def prep_rebuild(self, h, start, user):
        """(DSV41_PH_PREP, host only) the host tensors of every group's key pieces of a rebuild of [start, h) for local user ``user``,
        kept under (group, user, s, E, piece size): rebuild_iter replays them. -> pieces"""
        st = self.store
        cache = self.__dict__.setdefault("_prep", {})
        n = 0
        for Ls, tr in self._trs.items():
            r, P = tr["r"], tr["P"]
            E, s = int(h) // r, int(start) // r
            if E <= s:
                continue
            pk = (tuple(Ls), int(user), int(s), int(E), int(P))
            if pk not in cache:
                pids_all, cid_all = self._plan_key_pieces(Ls, user, s, E, P)
                _prep_put(
                    cache,
                    pk,
                    [
                        (st._host_rep(a.reshape(1, -1)), st._host_rep(b.reshape(1, -1)))
                        for a, b in zip(pids_all, cid_all)
                    ],
                )
            n += len(cache[pk])
        return n

    def _plan_key_pieces(self, Ls, u, s, E, P):
        """every group piece of a traced rebuild at once (vectorized; option 1): -> (pids [pieces, K npg] int32: the slab pages of local
        user u's slots of each piece (the same on every mesh row: only the user's row's result is selected), SKIP past its slots;
        cid [pieces, HDR + 2 K n_out] int32: copy_multi's tables) = _pids_host / _cid_host of every piece"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR

        st = self.store
        cols, R, K = int(st.cols), int(st.rows), len(Ls)
        NL = int(st.owners[Ls[0]].k_cache.shape[2])
        nt = P // cols // 32
        n_out = P // R // 32 * TILES_W
        c0 = torch.arange(int(s), int(E), int(P))
        t0 = (int(u) * NL + c0 // cols) // 32
        ntv = torch.clamp(NL // 32 - (c0 // cols) // 32, min=0, max=nt)
        tr_ = torch.arange(nt)
        pv = ((t0[:, None] + tr_[None, :])[:, :, None] * TILES_W + torch.arange(TILES_W)[None, None, :]).reshape(
            len(c0), -1
        )
        pv = torch.where(
            (tr_[None, :, None] < ntv[:, None, None]).expand(-1, -1, TILES_W).reshape(len(c0), -1), pv, SKIP
        )
        pids = pv.repeat(1, K).to(torch.int32)
        dst = (c0 // R)[:, None] // 32 * TILES_W + torch.arange(n_out)[None, :]
        dst = torch.where(dst < self.crows[Ls[0]] // 32 * TILES_W, dst, SKIP)
        sids = torch.arange(K * n_out).expand(len(c0), -1)
        cid = torch.cat([torch.zeros(len(c0), HDR, dtype=torch.long), sids, dst.repeat(1, K)], dim=1).to(torch.int32)
        return pids, cid

    def free_trace(self):
        st = self.store
        for tr in self._trs.values():
            if "tid" in tr:
                self.ttnn.release_trace(st.md, tr["tid"])
                _unregister_kept(tr["tid"])
            st._free(
                [tr[k] for k in ("pids", "sel", "cid", "stage", "gt", "gs", "sbase") if k in tr] + tr["keep"], keep=()
            )
        self._trs = {}

    def warm_rebuild_all(self):
        """rebuild_all's programs (every group size and piece size a request can use, every id SKIP: nothing moves), before rel7's
        first capture."""
        for r, Ls_all in self._by_ratio():
            sizes = self._key_sizes(r)
            done = set()
            for P0 in sizes:
                k = max(1, self._key_cap() // P0)
                for i in range(0, len(Ls_all), k):
                    Ls = Ls_all[i : i + k]
                    for P in sizes:
                        if P <= P0 and (len(Ls), P) not in done:
                            done.add((len(Ls), P))
                            if self.sel_cache_on():  # (step 0: this shape's sel for every mesh row, persistent)
                                for m in range(self.sp):
                                    if (r, P, len(Ls), m) not in self._sel:
                                        self._sel[(r, P, len(Ls), m)] = self.store._upload(
                                            self._sel_multi(r, P, len(Ls), m), dims=(0, None)
                                        )
                            self._key_piece_multi(Ls, r, 0, 0, P, 0, warm=True)

    def warm_rebuild(self):
        """The rebuild's programs (one piece per owner ratio, every id SKIP: nothing moves), before rel7's first capture."""
        st = self.store
        done = set()
        for layer, ix in st.owners.items():
            r = int(ix.ratio)
            if r in done:
                continue
            done.add(r)
            P = self._piece_rows(r)
            sel = st._upload(torch.zeros(self.sp, P // self.sp, dtype=torch.long), dims=(0, None))
            self._key_piece(layer, ix, 0, 0, P, sel, 0, warm=True)
            st._free([sel], keep=(self.buf[layer],))

    def warm(self):
        """Every append program (each chunk rows n), all ids SKIP (nothing written), before rel7's first capture."""
        ttnn, st = self.ttnn, self.store
        for n, ids in self._ids.items():
            ttnn.copy_host_to_device_tensor(
                st._host(torch.full((self.sp, int(ids.shape[-1])), SKIP), dims=(0, None)), ids
            )
            self._cur[n] = None
            from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

            for layer in self.buf:
                z = ttnn.zeros([1, 1, n, KEY_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=st.md)
                t = ttnn.typecast(z, ttnn.bfloat8_b)
                row_copy_raw(
                    self.buf[layer], t, ids, int(ids.shape[-1]), base_offset=0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE
                )
                st._free([z, t], keep=(self.buf[layer],))
                break  # (one program a chunk rows n: the owners share its shape)

    def free(self):
        self.free_trace()
        for t in [*self.buf.values(), *self._ids.values(), *self._sel.values()]:
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self.buf, self._ids, self._sel = {}, {}, {}


class RingCarryLoader:
    """ST-3 (coordinator 12-03: P reads its window carry at h from the store's rings, on device, no host bridge): the user's rel7 ring
    rows of positions [h - 128, h) (fp8, slot p % R of the layer's ring, the user's mesh row: written by put_carry at a request end /
    a user switch, or by the APC's halo restore) into P's window ring ([1, 1, 192, 512] bf16, position p at row p % 192, every chip):

      (1)+(2) rel7's exact fp8 -> bf16 row gather (paged_gather_rows: subnormals included) on the user's mesh row (ids: the ring
          rows, device data) into a persistent bf16 staging,
      (3) the gather over the mesh rows (P's CCL, into a persistent output: every chip gets every row's block),
      (4) copy_offs into P's ring: source start = the user's row's block, destination rows p % 192 (both in the id table: device
          data; the bf16 rows 1024 B).

    Every buffer and id table is made here (before rel7's first capture); every op has one shape (128 rows); warm() builds them.
    P's host bookkeeping is TtWindowCache.load_ring_device (the load_host path's, minus the host rows)."""

    W = 128

    def __init__(self, store, all_gather_sp_out, p_ring=192):
        ttnn = store.ttnn
        self.ttnn, self.store, self.g, self.P = ttnn, store, all_gather_sp_out, int(p_ring)
        R = int(store.rows)
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.st8 = None  # (the fp8 staging of the typecast path: paged_gather_rows decodes into st16 directly)
        self.st16 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.W, ROW_B]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        self.gath = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, R * self.W, ROW_B]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        self.ids_g = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR

        self.HDR = HDR
        self.ids_w = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HDR + self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        self.nl, self.st16_all, self.gath_all, self.ids_ga, self.ids_ma = None, None, None, None, None  # (ensure_batch)

    def ensure_batch(self, nl):
        """PONE_STORE_LOAD_BATCH=1 (load_all): ``nl`` layers a dispatch set: a staging [1, 1, nl x 128, 512] bf16, the mesh gather's output
        [1, 1, rows x nl x 128, 512] bf16, the gather ids [1, nl x 128] and the copy ids [1, HDR + 2 nl x 128]; allocated here (before
        rel7's first capture; warm_batch builds the programs). Size a chip: nl x 128 KiB x (1 + mesh rows) (nl 21, 4 rows: 13.1 MiB).
        """
        ttnn, st = self.ttnn, self.store
        nl = int(nl)
        if self.nl == nl:
            return
        self.free_batch()
        dram = ttnn.DRAM_MEMORY_CONFIG
        R = int(st.rows)
        self.nl = nl
        self.st16_all = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, nl * self.W, ROW_B]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        self.gath_all = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, R * nl * self.W, ROW_B]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        self.ids_ga = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nl * self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )
        self.ids_ma = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.HDR + 2 * nl * self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, st.md, dram
        )

    def batch_bytes_per_chip(self):
        return 0 if self.nl is None else self.nl * self.W * 2 * ROW_B * (1 + int(self.store.rows))

    def load_all(self, pairs, h, user=None, warm=False):
        """PONE_STORE_LOAD_BATCH=1: ``pairs`` [(layer, P ring tensor)] <- each layer's rows of positions [h - 128, h) from the user's
        rel7 rings, ``nl`` layers a set: ONE exact fp8 -> bf16 gather (paged_gather_rows), ONE mesh gather and ONE copy_multi a set
        (instead of those + 2 id uploads a layer). The same ring rows as load a layer (G0). -> sets."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_multi
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_gather_rows

        ttnn, st = self.ttnn, self.store
        assert self.nl is not None, "load_all: ensure_batch first"
        user = st._bound().user if user is None else int(user)
        mrow, R, nl, W = user // st.U, int(st.rows), self.nl, self.W
        sets = 0
        for s0 in range(0, len(pairs), nl):
            part = list(pairs[s0 : s0 + nl])
            g_all = torch.full((R, nl * W), SKIP, dtype=torch.long)
            sids = torch.zeros(nl * W, dtype=torch.long)
            dids = torch.full((nl * W,), SKIP, dtype=torch.long)
            dsts = []
            for k, (L, ring_t) in enumerate(part):
                dsts.append(ring_t)
                if warm:
                    continue
                g, dst, _src0 = self.ids(L, h, user=user)
                g_all[:, k * W : (k + 1) * W] = g
                dids[k * W : (k + 1) * W] = dst
                sids[k * W : (k + 1) * W] = mrow * nl * W + k * W + torch.arange(W)
            dsts += [dsts[0]] * (nl - len(dsts))
            ttnn.copy_host_to_device_tensor(st._host(g_all, dims=(0, None)), self.ids_ga)
            w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), sids, dids])
            ttnn.copy_host_to_device_tensor(st._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), self.ids_ma)
            paged_gather_rows(st.pool.pool, self.ids_ga, out=self.st16_all, n_cores=64)
            self.g(self.st16_all, self.gath_all)  # (every chip: every mesh row's block, the user's at mrow x nl x 128)
            copy_multi(dsts, self.gath_all, self.ids_ma, W, base=0, n_cores=64, row_b=2 * ROW_B)
            sets += 1
        st.stats["carry_loads"] = st.stats.get("carry_loads", 0) + (0 if warm else len(pairs))
        st.stats["carry_load_sets"] = st.stats.get("carry_load_sets", 0) + (0 if warm else sets)
        return sets

    def warm_batch(self, ring_t):
        """load_all's programs (all ids SKIP: nothing moves), before rel7's first capture; ``ring_t``: any P ring tensor"""
        b = self.store.binding
        self.load_all([(0, ring_t)], self.W, user=0 if b is None else b.user, warm=True)

    def free_batch(self):
        for t in (self.st16_all, self.gath_all, self.ids_ga, self.ids_ma):
            if t is not None and t.is_allocated():
                self.ttnn.deallocate(t)
        self.nl, self.st16_all, self.gath_all, self.ids_ga, self.ids_ma = None, None, None, None, None

    def ids(self, layer, h, user=None, mrow=None):
        """host (int64 [R, W] gather ids, int64 [W] ring rows, src0): the ring rows of positions [h - 128, h) of ``layer``'s slot for
        the user (its mesh row; SKIP elsewhere and for p < 0) and P's ring rows p % 192 (SKIP for p < 0)."""
        st = self.store
        b = st._bound() if user is None else None
        user = b.user if user is None else int(user)
        mrow = (user // st.U) if mrow is None else int(mrow)
        Rr = int(st.pool.ring_rows)
        attns = getattr(st.d, "attns", None)
        slot = int(attns[int(layer)].ring_slot) if attns is not None else int(layer)
        base = int(st.pool.ring_base(slot)) + (user % st.U) * Rr
        p = int(h) - self.W + torch.arange(self.W)
        src = torch.where(p >= 0, base + p % Rr, torch.full_like(p, SKIP))
        g = torch.full((int(st.rows), self.W), SKIP, dtype=torch.long)
        g[mrow] = src
        dst = torch.where(p >= 0, p % self.P, torch.full_like(p, SKIP))
        return g, dst, mrow * self.W

    def load(self, layer, h, ring_t, user=None, warm=False):
        """P's ring tensor ``ring_t`` ([1, 1, 192, 512] bf16) <- the user's rel7 ring rows of positions [h - 128, h) (rows of the other
        positions: as they were; P's bookkeeping marks only [h - 128, h) held)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_offs

        ttnn, st = self.ttnn, self.store
        g, dst, src0 = self.ids(layer, h, user=user)
        if warm:
            g[:] = SKIP
            dst[:] = SKIP
        ttnn.copy_host_to_device_tensor(st._host(g, dims=(0, None)), self.ids_g)
        w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), dst])
        w[0] = src0
        ttnn.copy_host_to_device_tensor(st._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), self.ids_w)
        # (rel7's exact fp8 -> bf16 row gather, subnormals included: paged_kernels/row_gather.cpp, the same decode as rel7's decode
        # kernels; ttnn.typecast fp8 -> bf16 flushes e4m3 subnormals to zero, PAGED_NOTES open item 2, g1_switch3 [M .32])
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_gather_rows

        paged_gather_rows(st.pool.pool, self.ids_g, out=self.st16)
        self.g(self.st16, self.gath)  # (every chip: every mesh row's block, the user's at mrow x 128)
        copy_offs(ring_t, self.gath, self.ids_w, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)
        st.stats["carry_loads"] = st.stats.get("carry_loads", 0) + 1

    def load_rows(self, rows_t, h, ring_t, user=None):
        """The EXACT carry (coordinator 12-03: APC hits): bf16 rows of positions [h - 128, h) as given ([1, 1, 128, 512] bf16 ROW_MAJOR,
        valid on the user's mesh row: the APC's restored halo record, P's carry format) -> P's ring rows p % 192 on every chip, without
        the rings' fp8: the gather over the mesh rows + copy_offs (the same programs as load's last two steps)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_offs

        ttnn, st = self.ttnn, self.store
        assert (int(rows_t.shape[-2]), int(rows_t.shape[-1])) == (
            self.W,
            ROW_B,
        ) and rows_t.dtype == ttnn.bfloat16, rows_t.shape
        _g, dst, src0 = self.ids(0, h, user=user)
        w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), dst])
        w[0] = src0
        ttnn.copy_host_to_device_tensor(st._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), self.ids_w)
        self.g(rows_t, self.gath)
        copy_offs(ring_t, self.gath, self.ids_w, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)
        st.stats["carry_loads"] = st.stats.get("carry_loads", 0) + 1

    def load_rows_all(self, rows, pairs, h, user=None):
        """PONE_STORE_LOAD_BATCH=1, the EXACT carry of an APC hit for several layers at once (apc's carry_restored, coordinator 12-04):
        ``rows`` (store_api.ContiguousRows): ONE [1, 1, nl x 128, 512] bf16 ROW_MAJOR tensor, layer rows.layers[j] at rows j x 128, valid
        on the user's mesh row (nl = ensure_batch's: the warmed gather shape) -> each (layer, P ring tensor) of ``pairs`` (<= nl): ONE
        mesh gather + ONE copy_multi + one id upload, instead of an upload + 2 dispatches a layer (load_rows). The same P ring rows as
        load_rows a layer (G0); the same programs as load_all's last two steps (warm_batch). -> 1."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_multi

        ttnn, st = self.ttnn, self.store
        assert self.nl is not None, "load_rows_all: ensure_batch first"
        t, nl, W = rows.tensor, self.nl, self.W
        assert (int(t.shape[-2]), int(t.shape[-1])) == (
            nl * W,
            ROW_B,
        ) and t.dtype == ttnn.bfloat16, (
            f"load_rows_all: rows must be [1, 1, {nl} x 128, 512] bf16 (the batch's nl), got {tuple(t.shape)}"
        )
        assert len(pairs) <= nl and len(rows.layers) <= nl, (len(pairs), len(rows.layers), nl)
        user = st._bound().user if user is None else int(user)
        mrow = user // st.U
        p = int(h) - W + torch.arange(W)
        dst = torch.where(p >= 0, p % self.P, torch.full_like(p, SKIP))
        sids = torch.zeros(nl * W, dtype=torch.long)
        dids = torch.full((nl * W,), SKIP, dtype=torch.long)
        dsts = []
        for k, (L, ring_t) in enumerate(pairs):
            dsts.append(ring_t)
            j = rows.layers.index(int(L))
            sids[k * W : (k + 1) * W] = mrow * nl * W + j * W + torch.arange(W)
            dids[k * W : (k + 1) * W] = dst
        dsts += [dsts[0]] * (nl - len(dsts))
        w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), sids, dids])
        ttnn.copy_host_to_device_tensor(st._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), self.ids_ma)
        self.g(t, self.gath_all)  # (every chip: every mesh row's block, the user's at mrow x nl x 128)
        copy_multi(dsts, self.gath_all, self.ids_ma, W, base=0, n_cores=64, row_b=2 * ROW_B)
        st.stats["carry_loads"] = st.stats.get("carry_loads", 0) + len(pairs)
        st.stats["carry_load_sets"] = st.stats.get("carry_load_sets", 0) + 1
        return 1

    def warm(self, ring_t):
        """Every program of a load (all ids SKIP: nothing moves), before rel7's first capture; ``ring_t``: any P ring tensor."""
        st = self.store
        b = st.binding
        self.load(0, self.W, ring_t, user=0 if b is None else b.user, warm=True)

    def free(self):
        for t in (self.st8, self.st16, self.gath, self.ids_g, self.ids_w):
            if t is not None and t.is_allocated():
                self.ttnn.deallocate(t)
        self.free_batch()


def switch_halo_on() -> bool:
    """PONE_STORE_SWITCH_HALO=1 (coordinator 12-03, default off; wire turns it on in the PONE composition after its G1): a request's
    final carry is also kept in the store's per-user bf16 switch halos, and a resume of that user at that point (a user switch back)
    loads P's window from them exactly instead of the fp8 rings."""
    import os

    return os.environ.get("PONE_STORE_SWITCH_HALO", "0") == "1"


class SwitchHalos:
    """Per-user bf16 window halos for exact user switches (coordinator 12-03 (b)): one slot per user (B users) x layer, the 128 window
    rows [c - 128, c) of a suspended request in natural order (P's carry format, bf16: exact), [1, 1, B x NL x 128, 512] bf16
    ROW_MAJOR on every chip, allocated here (before rel7's capture). save: the final carry's rows (natural or snapshot order: the
    rows land at their natural place) -> the slot (copy_offs, ids as data); load: the slot -> P's ring rows p % 192 (copy_offs, the
    slot's start in the id header). Host bookkeeping ``held[(user, layer)] = c``. Size: B x NL x 128 KiB a chip (B 16, NL 21: 42 MiB).
    """

    W = 128

    def __init__(self, store, layers, users, p_ring=192):
        ttnn = store.ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import HDR

        self.ttnn, self.store, self.HDR, self.P = ttnn, store, HDR, int(p_ring)
        self.layers = [int(L) for L in layers]
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.B = int(users)
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.buf = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.B * len(self.layers) * self.W, ROW_B]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            store.md,
            dram,
        )
        self.ids_s = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HDR + self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        self.ids_l = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HDR + self.W]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, dram
        )
        self.held = {}
        self.ids_sa = None  # (put_carries' one save of every layer: ensure_batch)
        self.nl_l, self.ids_la = None, None  # (load_window_carry's one load of every layer: ensure_load_batch)

    def ensure_batch(self, nl):
        """the batched save's id table [1, HDR + nl x 128] (PONE_STORE_CARRY_BATCH; allocated at attach, before rel7's capture)"""
        n = self.HDR + int(nl) * self.W
        if self.ids_sa is not None and int(self.ids_sa.shape[-1]) == n:
            return
        if self.ids_sa is not None and self.ids_sa.is_allocated():
            self.ttnn.deallocate(self.ids_sa)
        self.ids_sa = self.ttnn.allocate_tensor_on_device(
            self.ttnn.Shape([1, n]),
            self.ttnn.uint32,
            self.ttnn.ROW_MAJOR_LAYOUT,
            self.store.md,
            self.ttnn.DRAM_MEMORY_CONFIG,
        )

    def ensure_load_batch(self, nl):
        """PONE_STORE_LOAD_BATCH=1 (load_all): the copy ids [1, HDR + 2 nl x 128] of ``nl`` layers a dispatch (before rel7's capture)"""
        nl = int(nl)
        if self.nl_l == nl:
            return
        if self.ids_la is not None and self.ids_la.is_allocated():
            self.ttnn.deallocate(self.ids_la)
        self.nl_l = nl
        self.ids_la = self.ttnn.allocate_tensor_on_device(
            self.ttnn.Shape([1, self.HDR + 2 * nl * self.W]),
            self.ttnn.uint32,
            self.ttnn.ROW_MAJOR_LAYOUT,
            self.store.md,
            self.ttnn.DRAM_MEMORY_CONFIG,
        )

    def load_all(self, user, pairs, h, tag=None, warm=False):
        """PONE_STORE_LOAD_BATCH=1: ``pairs`` [(layer, P ring tensor)] <- the user's switch slots holding [h - 128, h) (rows p % 192, every
        chip), ``nl_l`` layers a copy_multi (one dispatch + one id upload a set instead of those a layer). -> sets."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_multi

        assert self.nl_l is not None, "load_all: ensure_load_batch first"
        nl, W = self.nl_l, self.W
        p = int(h) - W + torch.arange(W)
        dst = torch.where(p >= 0, p % self.P, torch.full_like(p, SKIP))
        sets = 0
        for s0 in range(0, len(pairs), nl):
            part = list(pairs[s0 : s0 + nl])
            sids = torch.zeros(nl * W, dtype=torch.long)
            dids = torch.full((nl * W,), SKIP, dtype=torch.long)
            dsts = []
            for k, (L, ring_t) in enumerate(part):
                dsts.append(ring_t)
                if warm:
                    continue
                assert self.holds(user, L, h, tag), (user, L, h, tag, self.held.get((int(user), int(L))))
                sids[k * W : (k + 1) * W] = self._base(user, L) + torch.arange(W)
                dids[k * W : (k + 1) * W] = dst
            dsts += [dsts[0]] * (nl - len(dsts))
            w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), sids, dids])
            self.ttnn.copy_host_to_device_tensor(
                self.store._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), self.ids_la
            )
            copy_multi(dsts, self.buf, self.ids_la, W, base=0, n_cores=64, row_b=2 * ROW_B)
            sets += 1
        return sets

    def warm_load_batch(self, ring_t):
        """load_all's program (all ids SKIP), before rel7's first capture"""
        self.load_all(0, [(self.layers[0], ring_t)], self.W, warm=True)

    def bytes_per_chip(self):
        return self.B * len(self.layers) * self.W * 2 * ROW_B

    def _base(self, user, layer):
        return (int(user) * len(self.layers) + self.li[int(layer)]) * self.W

    def _put(self, t, src0, dst):
        w = torch.cat([torch.zeros(self.HDR, dtype=torch.long), dst])
        w[0] = int(src0)
        self.ttnn.copy_host_to_device_tensor(self.store._host(w.reshape(1, -1).to(torch.int32), dims=(None, None)), t)

    def save(self, user, layer, rows_t, end, order="natural", tag=None):
        """``rows_t`` [1, 1, 128, 512] bf16 on every chip: positions [end - 128, end) in ``order`` (p_store.carry_positions); held for the
        request ``tag`` (the store binding's)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import carry_positions, copy_offs

        if int(layer) not in self.li:
            return False
        pos = carry_positions(int(end), order)
        nat = pos - (int(end) - self.W)  # (each row's natural index)
        dst = torch.where(pos >= 0, self._base(user, layer) + nat, torch.full_like(pos, SKIP))
        self._put(self.ids_s, 0, dst)
        copy_offs(self.buf, rows_t, self.ids_s, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)
        self.held[(int(user), int(layer))] = (int(end), tag)
        return True

    def save_all(self, user, layers, rows_all, end, orders, tag=None):
        """put_carries: ``rows_all`` [1, 1, 128 NL, 512] bf16 (block k = ``layers[k]``'s carry at ``end`` in ``orders[layer]``; layers not in
        ``orders`` or not kept here skipped) -> every slot in ONE copy_offs (the same rows as save a layer)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import carry_positions, copy_offs

        n = len(layers) * self.W
        assert self.ids_sa is not None and int(self.ids_sa.shape[-1]) == self.HDR + n, "save_all: ensure_batch first"
        end = int(end)
        dst = torch.full((n,), SKIP, dtype=torch.long)
        saved = []
        for k, L in enumerate(layers):
            o = orders.get(int(L))
            if o is None or int(L) not in self.li:
                continue
            pos = carry_positions(end, o)
            nat = pos - (end - self.W)
            dst[k * self.W : (k + 1) * self.W] = torch.where(
                pos >= 0, self._base(user, L) + nat, torch.full_like(pos, SKIP)
            )
            saved.append(int(L))
        self._put(self.ids_sa, 0, dst)
        copy_offs(self.buf, rows_all, self.ids_sa, n, base=0, n_cores=64, row_b=2 * ROW_B)
        for L in saved:
            self.held[(int(user), L)] = (end, tag)
        return len(saved)

    def warm_batch(self, rows_all):
        """save_all's program (all ids SKIP), before rel7's first capture"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_offs

        n = int(self.ids_sa.shape[-1]) - self.HDR
        self._put(self.ids_sa, 0, torch.full((n,), SKIP, dtype=torch.long))
        copy_offs(self.buf, rows_all, self.ids_sa, n, base=0, n_cores=64, row_b=2 * ROW_B)

    def drop(self, user):
        """forget every slot of ``user`` (host only): a fresh request of that user id (PagedPStore.bind at 0) or its release; a halo is then
        only ever held by the user's live, suspended request (wire review 12-03: held survived requests, a later request resuming at the
        same h would have loaded another request's rows)"""
        for k in [k for k in self.held if k[0] == int(user)]:
            del self.held[k]

    def holds(self, user, layer, h, tag):
        """the slot of (user, layer) holds [h - 128, h) saved for request ``tag`` (None never matches: an untagged request has no halo)"""
        e = self.held.get((int(user), int(layer)))
        return tag is not None and e is not None and e == (int(h), tag)

    def held_at(self, user, layer):
        """the end the slot of (user, layer) holds (any request), or None"""
        e = self.held.get((int(user), int(layer)))
        return None if e is None else e[0]

    def tag_of(self, user, layer):
        e = self.held.get((int(user), int(layer)))
        return None if e is None else e[1]

    def load(self, user, layer, h, ring_t, tag):
        """the slot of (user, layer) holding [h - 128, h) for request ``tag`` -> P's ring rows p % 192 (every chip); refuses another
        request's halo."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_offs

        assert self.holds(user, layer, h, tag), (user, layer, h, tag, self.held.get((int(user), int(layer))))
        p = int(h) - self.W + torch.arange(self.W)
        dst = torch.where(p >= 0, p % self.P, torch.full_like(p, SKIP))
        self._put(self.ids_l, self._base(user, layer), dst)
        copy_offs(ring_t, self.buf, self.ids_l, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)

    def warm(self, rows_t, ring_t):
        """save / load programs (all ids SKIP: nothing moves), before rel7's first capture."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_store import copy_offs

        skip = torch.full((self.W,), SKIP, dtype=torch.long)
        self._put(self.ids_s, 0, skip)
        copy_offs(self.buf, rows_t, self.ids_s, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)
        self._put(self.ids_l, 0, skip)
        copy_offs(ring_t, self.buf, self.ids_l, self.W, base=0, n_cores=min(64, self.W), row_b=2 * ROW_B)

    def free(self):
        for t in (self.buf, self.ids_s, self.ids_l, self.ids_sa, self.ids_la):
            if t is not None and t.is_allocated():
                self.ttnn.deallocate(t)
