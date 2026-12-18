# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace (relpf/pone/audit_trace.md, state/pone_trace_to_store.md, state/pone_kern_to_trace.md): the CHUNK SCALARS.

Everything a captured P chunk needs that changes from chunk to chunk is DEVICE DATA here, written by host-to-device copies
before every P chunk (eager or replayed; CQ0-ordered behind the previous chunk's work). Two forms, both allocated at P's load
(before rel7's first capture) and never reallocated:
  * the TABLE: one uint32 [1, 64] tensor a mesh (DRAM interleaved, replicated: one 256 B page at a fixed address).
    Words 0-31 are P's (``P_WORDS``: base values; kern's indirect value slots derive theirs with a per-run
    (shift, mul, add)), words 32-63 the store's (``PagedPStore.scalar_words``).
  * named SCALARS: persistent [1, 1] uint32 tensors for stock ops whose trace-safe form reads a 1-element device tensor
    (ring_indexer_score_dsa chunk_start_idx_tensor / valid_end_tensor, topk_large_indices valid_length_tensor,
    block_max_bf16 n_tensor, update_padded_kv_cache's metadata tensors). A call site declares one at load with a VALUE
    FUNCTION of the chunk context; ``begin_chunk`` evaluates every function and writes every scalar.
The chunk context (``Ctx``): start, end (the real end), run_end, chunk (the model's chunk), slot. Values are computed on
the host into exactly what the scalar / runtime arg held before (no device arithmetic beyond kern's affine).
Default off: nothing is allocated or used unless PONE_P_TRACE=1 (``on``)."""

from __future__ import annotations

import os

WORDS = 64  # one 256 B page, kern's prepared_program table (TABLE_WORDS = 64): P 0-31, the store 32-63
STORE_FIRST, STORE_END = 32, 64
P_FREE = 8  # the first word of P's named ranges (0-7: the base values)
_RANGES = ((P_FREE, STORE_FIRST),)  # words_for's ranges (8-31)
U32 = 0xFFFFFFFF


def _ceil32(x: int) -> int:
    return -(-int(x) // 32) * 32


# v0 word map (P: 0-31, store: 32-63): name -> (index, value function of the chunk context)
_P_FNS = {
    "start": (0, lambda c: c["start"]),
    "end": (1, lambda c: c["end"]),
    "run_end": (2, lambda c: c["run_end"]),
    "chunk": (3, lambda c: c["chunk"]),
    "slot": (4, lambda c: c["slot"]),
    "wblock_k": (5, lambda c: (c["start"] % c["chunk"]) // 32),  # the chunk start's 32-row block within its chunk
    "ring_off": (6, lambda c: c["start"] % 192),  # the window ring offset
    "partial_len": (7, lambda c: c["end"] - c["start"]),
    # 8-31: named ranges (ChunkScalars.words_for: the non-affine values of kern's indirect slots), then 64-127
}
P_WORDS = {k: v[0] for k, v in _P_FNS.items()}
CTX_KEYS = ("start", "end", "run_end", "chunk", "slot")


def on() -> bool:
    return os.environ.get("PONE_P_TRACE", "0") == "1"


def ctx_of(start: int, chunk: int, end: int | None = None, run_end: int | None = None, slot: int = 0) -> dict:
    """the chunk context (host ints): end defaults to start + chunk, run_end to end"""
    start, chunk = int(start), int(chunk)
    end = start + chunk if end is None else int(end)
    run_end = end if run_end is None else int(run_end)
    if start % 32 or chunk <= 0 or not start < end <= start + chunk or run_end < end:
        raise ValueError(f"chunk context: start {start} end {end} run_end {run_end} chunk {chunk}")
    return dict(start=start, end=end, run_end=run_end, chunk=chunk, slot=int(slot))


def words_of(ctx: dict, extra: dict | None = None, store_words: list | None = None) -> list:
    """the table words of a chunk context: P's derivable words from ``ctx``, ``extra`` named P words (overrides),
    the store's 32 words (CPU-testable, no ttnn)."""
    vals = {k: f(ctx) for k, (_, f) in _P_FNS.items() if f is not None}
    vals.update(extra or {})
    return pack(vals, store_words)


def pack(p_values: dict, store_words: list | None = None) -> list:
    """host: named P values + the store's 32 words -> the WORDS-word list (unset words 0). Refuses unknown names, values outside
    uint32 and a store list of the wrong length (CPU-testable, no ttnn)."""
    w = [0] * WORDS
    for k, v in p_values.items():
        if k not in P_WORDS:
            raise KeyError(f"chunk scalar {k!r} is not in the v0 word map")
        v = int(v)
        if not 0 <= v <= U32:
            raise ValueError(f"chunk scalar {k}={v} is not a uint32")
        w[P_WORDS[k]] = v
    if store_words is not None:
        if len(store_words) != STORE_END - STORE_FIRST:
            raise ValueError(f"store words: {len(store_words)} given, {STORE_END - STORE_FIRST} expected")
        for i, v in enumerate(store_words):
            v = int(v)
            if not 0 <= v <= U32:
                raise ValueError(f"store word {STORE_FIRST + i}={v} is not a uint32")
            w[STORE_FIRST + i] = v
    return w


def pow2_ratio(chunk_start: int, value: int):
    """k with value == chunk_start / 2^k exactly (a position of the chunk in token or compressed units: an indirect slot
    then reads word 0 >> k), 0 for (0, 0), None otherwise"""
    S, v = int(chunk_start), int(value)
    if v == 0:
        return 0 if S == 0 else None
    q, r = divmod(S, v)
    if r or q == 0 or q & (q - 1):
        return None
    return q.bit_length() - 1


# ------------------------------------------------------------------ the value functions of the stock-op call sites
def ix_start_rows(ratio: int):
    """ring_indexer_score_dsa chunk_start_idx_tensor (natural_query_blocks metadata): the chunk's first KEY ROW"""
    return lambda c: c["start"] // ratio


def ix_kv_len(ratio: int, capacity: int, chunk: int):
    """the scored key rows = TtIndexer.scores' kv_len (min(t, ceil32((start + chunk) // ratio))): the score's
    valid_end_tensor and the top-k's valid_length_tensor"""
    return lambda c: min(int(capacity), _ceil32((c["start"] + int(chunk)) // ratio))


def ix_bsel_blocks(ratio: int, capacity: int, chunk: int, block: int):
    """the block path's valid blocks (block_max_bf16 n_tensor / the block top-k's valid_length_tensor)"""
    kv = ix_kv_len(ratio, capacity, chunk)
    return lambda c: kv(c) // int(block)


def upkv_scalars(mesh, slot: int, ratio: int, start: int, end: int):
    """update_padded_kv_cache's per-element-tensor form (pone perf-trace, PONE_P_TRACE=1): (slot, kv_actual_global,
    valid_global) as persistent [1, 1] scalars in the cache's row units (start / ratio, ceil32(end) / ratio: what the
    DeviceScalars path sliced; ratio 1: start, end), or None (off, or the chunk scalars do not hold this (start, end):
    the caller keeps its host-scalar path). Declared at the first call (warm-up, before any capture)."""
    cs = instance(mesh)
    if cs is None or cs.ctx is None or cs.ctx["start"] != int(start) or cs.ctx["end"] != int(end) or start % 32:
        return None
    r = int(ratio)
    slot_t = cs.declare(("const", int(slot)), lambda c, v=int(slot): v)
    if r == 1:
        kv = cs.declare(("upkv_start", 1), lambda c: c["start"])
        valid = cs.declare(("upkv_end", 1), lambda c: c["end"])
    else:
        kv = cs.declare(("upkv_start", r), lambda c, r=r: c["start"] // r)
        valid = cs.declare(("upkv_end", r), lambda c, r=r: _ceil32(c["end"]) // r)
    return slot_t, kv, valid


def end_mask_on() -> bool:
    """trace B (audit_trace.md §15.1 step 2; PONE_P_TRACE_END_MASK=1, default off until its device check): a partial chunk's pad masks
    (attention TtWindowTables.mask_chip, compressor _gathered_tile / masked) compare against a device scalar, not a host float
    """
    import os

    return os.environ.get("PONE_P_TRACE_END_MASK", "0") == "1"


def valid_rows_f32(mesh, ratio: int, valid: int):
    """the chunk's valid rows end // r - start // r as an fp32 [1, 1, 1, 1] TILE device scalar for a pad mask's lt (``end_mask_on``),
    or None: off, no chunk context, or ``valid`` is not that value (the call site keeps its host float; checked every eager call)
    """
    if not end_mask_on():
        return None
    cs = instance(mesh)
    if cs is None or cs.ctx is None:
        return None
    r = int(ratio)
    fn = lambda c, r=r: int(c["end"]) // r - int(c["start"]) // r  # noqa: E731
    if fn(cs.ctx) != int(valid):
        return None
    return cs.declare_f32(("valid_rows", r), fn)


# ------------------------------------------------------------------ non-affine words (kern's indirect slots)
RING, SNAP, RING_PIECES = 192, 128, 4  # attention.RING, attention.SNAP, window_send.RING_PIECES


def ring_pieces(ctx: dict, q_rows: int, n: int) -> list:
    """WindowSend.fused's values for a chunk written by ``write_own(defer=True)`` (tt/attention.py): the ring pieces
    [(source row, ring row, rows)] of the chunk's last ring span [max(start, b - 192), b), b = ceil32(end), each chip q's
    part split at the ring's wrap (WindowRing.plan), flattened and zero-padded to 3 x RING_PIECES."""
    start, end = ctx["start"], ctx["end"]
    b = _ceil32(end)
    lo, hi = max(start, b - RING), b
    vals = []
    for q in range(int(n)):
        a, bb = max(lo - start, q * q_rows), min(hi - start, (q + 1) * q_rows)
        if a >= bb:
            continue
        p, r, stop = start + a, a - q * q_rows, start + bb
        while p < stop:
            slot = p % RING
            take = min(RING - slot, stop - p)
            vals += [r, slot, take]
            p += take
            r += take
    if len(vals) > 3 * RING_PIECES:
        raise ValueError(f"ring pieces: {len(vals) // 3} > {RING_PIECES} at {ctx}")
    return vals + [0] * (3 * RING_PIECES - len(vals))


def ring_rep(ctx: dict, rows: int) -> list:
    """the replicated window write's ring pieces (TtWindowCache.write below 128 query rows a chip: every chip the chunk's last ring span
    from the gathered [rows, 512] rows) = ring_pieces with one "chip" of all ``rows``: at most two pieces (the wrap), flattened, padded
    to 6 (attention._ring_rep_ind, PONE_P_TRACE_RING_REP)"""
    return ring_pieces(ctx, int(rows), 1)[:6]


def snap_codes(ctx: dict, q_rows: int, kv_block: int = 64, owned: bool = True) -> list:
    """SnapshotSend's dynamic values (rrp, cp) of a FULL continued chunk whose ring holds its last 128 rows (every block
    of the snapshot written by this chunk, owner = the chip whose rows they are): blocks k0 = 0, 32, 64, 96 at positions
    p = cap - 128 + ((k0 - cap) mod 128), cap = end // kv_block x kv_block (attention.snapshot_cap); rrp packs p mod 192,
    cp the owner chip, a byte a block (snapshot_send._call_dyn). ``owned`` False: the ring rows are on every chip (the
    window's replicated "bf16" format below 128 query rows a chip, TtWindowCache.write): code 0xFE ("local")."""
    start, end = ctx["start"], ctx["end"]
    cap = int(end) // int(kv_block) * int(kv_block)
    if cap - SNAP < start:
        raise ValueError(f"snap codes: the snapshot [{cap - SNAP}, {cap}) is not all this chunk's ({ctx})")
    rrp = cp = 0
    for b, k0 in enumerate(range(0, SNAP, 32)):
        p = cap - SNAP + ((k0 - cap) % SNAP)
        rrp |= (p % RING) << (8 * b)
        cp |= (((p - start) // int(q_rows)) if owned else 0xFE) << (8 * b)
    return [rrp, cp]


def carry_slots(ctx: dict) -> list:
    """the window carry [start - 128, start) as two 64-row ring reads (attention._ring_carry, PONE_P_IND_FABRIC): their
    ring rows (start - 128) mod 192 and (start - 64) mod 192. A 64-aligned start never splits a 64-row read at the ring's
    wrap (192 = 3 x 64), so the read is the same two page copies at every start mod 192 (only the words differ)."""
    s = int(ctx["start"])
    return [(s - 128) % RING, (s - 64) % RING]


def start_ind(mesh, pos: int, extra_shift: int, mul: int, expect: int):
    """kern's Ind(0, k + extra_shift, mul) = ((S >> (k + extra_shift)) * mul) for a position ``pos`` = S / 2^k of the chunk
    whose start S the table holds (a token or compressed position), checked == ``expect``; None (the caller's direct int)
    when indirect values are off, there is no chunk context, or pos is not S / 2^k"""
    try:
        from . import indirect
    except ImportError:
        return None
    if not indirect.on():
        return None
    cs = instance(mesh)
    if cs is None or cs.ctx is None:
        return None
    k = pow2_ratio(cs.ctx["start"], pos)
    if k is None:
        return None
    v = indirect.Ind(0, k + int(extra_shift), int(mul))
    if v.value(cs.words) != int(expect):
        raise AssertionError(
            f"start_ind: pos {pos} of the chunk at {cs.ctx['start']}: {v} gives {v.value(cs.words)}, not {expect}"
        )
    return v


def fabric_on() -> bool:
    """PONE_P_IND_FABRIC=1 (bring-up, default off even under PONE_P_TRACE until its device gate): the window ring pieces and
    the snapshot codes from named words (kern's WindowSend.fused_ind / SnapshotSend.call_ind)"""
    return os.environ.get("PONE_P_IND_FABRIC", "0") == "1"


def indirect_values(mesh, name: str, fn, host_vals: list):
    """kern's Ind for each of ``host_vals`` from P's named words ``name`` (``fn(ctx)`` fills them every chunk), or None:
    the call site keeps its direct values (off, no chunk context, words already frozen, or the table does not hold exactly
    ``host_vals``: the word function does not model this call; checked on every eager call)"""
    if not fabric_on():
        return None
    try:
        from . import indirect
    except ImportError:
        return None
    cs = instance(mesh)
    if not indirect.on() or cs is None or cs.ctx is None:
        return None
    try:
        base = cs.words_for(name, len(host_vals), fn)
    except RuntimeError:  # (frozen: a range first asked after the captures)
        return None
    if [int(v) for v in host_vals] != cs.words[base : base + len(host_vals)]:
        return None
    return [indirect.Ind(base + i) for i in range(len(host_vals))]


class ChunkScalars:
    """the device side of one mesh: ``table`` + named [1, 1] scalars (allocated at load, written by ``begin_chunk``)"""

    def __init__(self, mesh):
        import torch

        import ttnn

        self.mesh = mesh
        self._ttnn = ttnn
        self._mapper = ttnn.create_mesh_mapper(
            mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
        )
        self.table = self._dev(torch.zeros(1, WORDS, dtype=torch.int64))
        self._one = {}  # key -> (tensor, value function)
        self._f32 = (
            {}
        )  # key -> (fp32 [1, 1, 1, 1] TILE tensor, value function): trace B's pad-mask thresholds (valid_rows_f32)
        self._ext = {}  # name -> (first word, count, value function -> list of count ints): P's named ranges
        self._ext_next = [lo for lo, _ in _RANGES]  # (the next free word of each range)
        self._store_fn = None  # the store's words 32-63 of a chunk context (attach_store), or None (zeros)
        self.words = [0] * WORDS
        self.ctx = None  # the context of the last begin_chunk (call sites check their start against it)
        self.frozen = False  # set by the trace harness after the captures: no new scalar may be allocated
        # DSV41_PFSHORT_SCALAR_CACHE=1 (default off): the value each device scalar / the table last got from the host; a write of the same
        # value is skipped (only begin_chunk / write_words / declare write these tensors, nothing on the device does)
        self._cache_env = os.environ.get("DSV41_PFSHORT_SCALAR_CACHE", "0") == "1"
        self._cache_on = self._cache_env
        self._last = {}  # id(tensor) -> the value (int, float or the word list) last written
        self.writes = self.skipped = 0
        try:  # kern's indirect values (tt/indirect.py) read this table: register it (no-op where that module is absent)
            from . import indirect as _indirect

            _indirect.set_table(mesh, self.table)
        except ImportError:
            pass

    def _host(self, t):
        import torch

        ttnn = self._ttnn
        return ttnn.from_torch(
            t.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mapper
        )

    def _dev(self, t):
        ttnn = self._ttnn
        return ttnn.to_device(self._host(t), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def declare(self, key, fn=None):
        """a persistent [1, 1] uint32 device scalar ``key`` whose value is ``fn(ctx)`` (load time only: refused once
        frozen). A str key naming a P word without ``fn`` mirrors that word. Re-declaring returns the same tensor."""
        import torch

        hit = self._one.get(key)
        if hit is not None:
            return hit[0]
        if fn is None:
            if key not in _P_FNS or _P_FNS[key][1] is None:
                raise KeyError(f"chunk scalar {key!r}: no value function")
            fn = _P_FNS[key][1]
        if self.frozen:
            raise RuntimeError(f"chunk scalar {key!r} declared after the P captures (no allocation may follow them)")
        t = self._dev(torch.zeros(1, 1, dtype=torch.int64))
        self._last[id(t)] = 0
        self._one[key] = (t, fn)
        if self.ctx is not None:  # (declared mid-request on an eager path: give it the current chunk's value now)
            self._write_one(t, fn(self.ctx))
        return t

    def _host_f32(self, v: float):
        import torch

        ttnn = self._ttnn
        return ttnn.from_torch(
            torch.full((1, 1, 1, 1), float(v), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._mapper,
        )

    def declare_f32(self, key, fn):
        """trace B (audit_trace.md §15.1 step 2): a persistent fp32 [1, 1, 1, 1] TILE device scalar ``key`` = float(fn(ctx)) at every
        begin_chunk (an lt's broadcast operand; load time / first eager call only: refused once frozen)"""
        hit = self._f32.get(key)
        if hit is not None:
            return hit[0]
        if self.frozen:
            raise RuntimeError(f"chunk scalar {key!r} declared after the P captures (no allocation may follow them)")
        t = self._ttnn.to_device(self._host_f32(0.0), self.mesh, memory_config=self._ttnn.DRAM_MEMORY_CONFIG)
        self._f32[key] = (t, fn)
        self._last[id(t)] = 0.0
        if self.ctx is not None:
            self._write_f32(t, fn(self.ctx))
        return t

    def words_for(self, name, count: int, fn) -> int:
        """``count`` consecutive table words for ``name`` in P's named range (8-31), filled by
        ``fn(ctx)`` (a list of ``count`` ints) at every begin_chunk; returns the first word's index (load time; re-asking
        returns the same words). The non-affine values of kern's indirect slots (ring pieces, snapshot codes) live here.
        """
        hit = self._ext.get(name)
        if hit is not None:
            if hit[1] != count:
                raise ValueError(f"chunk words {name!r}: {count} asked, {hit[1]} given before")
            return hit[0]
        if self.frozen:
            raise RuntimeError(f"chunk words {name!r} asked after the P captures")
        for k, (lo, hi) in enumerate(_RANGES):
            if self._ext_next[k] + int(count) <= hi:
                base = self._ext_next[k]
                self._ext_next[k] += int(count)
                self._ext[name] = (base, int(count), fn)
                return base
        raise ValueError(f"chunk words {name!r}: {count} more do not fit (free {self._ext_next}, ranges {_RANGES})")

    def attach_store(self, fn) -> None:
        """the store's 32 words (32-63: view extents, key write bases, ring base; state/pone_store_to_trace.md) of every
        chunk from now on: ``fn(ctx)`` -> 32 ints (None detaches); begin_chunk's explicit store_words win"""
        self._store_fn = fn

    def scalar(self, key):
        return self._one[key][0]

    def has(self, key) -> bool:
        return key in self._one

    @property
    def tensor(self):
        """the table tensor (kern's prepared-program io entry: uint32 [1, 64], one 256 B page, fixed address)"""
        return self.table

    def address(self) -> int:
        return int(self.table.buffer_address())

    def _cache_switch(self) -> None:
        """DSV41_PFSHORT_SCALAR_CACHE_FILE: a live 0/1 switch (in-boot A/B), read once per chunk; the last written values are recorded either
        way, so switching on never skips a write the device has not seen"""
        f = os.environ.get("DSV41_PFSHORT_SCALAR_CACHE_FILE") if self._cache_env else None
        if f:
            try:
                with open(f) as fh:
                    self._cache_on = fh.read().strip() != "0"
            except OSError:
                self._cache_on = True

    def _same(self, t, v) -> bool:
        """DSV41_PFSHORT_SCALAR_CACHE: ``t`` already holds ``v`` (the last host write) and the cache is on; ``v`` is recorded as written"""
        k = id(t)
        if self._cache_on and k in self._last and self._last[k] == v:
            self.skipped += 1
            return True
        self._last[k] = v
        self.writes += 1
        return False

    def _write_one(self, t, v: int):
        import torch

        v = int(v)
        if not 0 <= v <= U32:
            raise ValueError(f"chunk scalar value {v} is not a uint32")
        if self._same(t, v):
            return
        self._ttnn.copy_host_to_device_tensor(self._host(torch.tensor([[v]], dtype=torch.int64)), t)

    def _write_f32(self, t, v):
        v = float(v)
        if self._same(t, v):
            return
        self._ttnn.copy_host_to_device_tensor(self._host_f32(v), t)

    def begin_chunk(self, start, chunk, end=None, run_end=None, slot=0, extra=None, store_words=None) -> list:
        """before a P chunk (eager or replay): the table and every declared scalar for this chunk, CQ0-ordered"""
        ctx = ctx_of(start, chunk, end, run_end, slot)
        self._cache_switch()
        if store_words is None and self._store_fn is not None:
            store_words = self._store_fn(ctx)
        words = words_of(ctx, extra, store_words)
        for name, (base, n, fn) in self._ext.items():
            try:
                vals = [int(v) for v in fn(ctx)]
            except (
                ValueError
            ):  # (a context the function does not model: zeros; the call site compares, then goes direct)
                vals = [0] * n
            if len(vals) != n:
                raise ValueError(f"chunk words {name!r}: {len(vals)} values, {n} expected")
            words[base : base + n] = vals
        self.write_words(words)
        for t, fn in self._one.values():
            self._write_one(t, fn(ctx))
        for t, fn in self._f32.values():
            self._write_f32(t, fn(ctx))
        self.ctx = ctx
        return words

    def write(self, p_values: dict, store_words: list | None = None) -> list:
        """the table only, from named P values (the scalars are not touched: use begin_chunk)"""
        return self.write_words(pack(p_values, store_words))

    def write_words(self, words: list) -> list:
        """the WORDS raw words (range-checked): one h2d of the table, CQ0-ordered"""
        import torch

        words = [int(v) for v in words]
        if len(words) != WORDS or any(not 0 <= v <= U32 for v in words):
            raise ValueError(f"chunk scalar table: {len(words)} words or a value outside uint32")
        self.words = words
        if not self._same(self.table, tuple(words)):
            self._ttnn.copy_host_to_device_tensor(self._host(torch.tensor([words], dtype=torch.int64)), self.table)
        return words


_BY_MESH: dict = {}


def instance(mesh):
    """the mesh's ChunkScalars (made at the first call, which is P's load), or None when PONE_P_TRACE is off"""
    if not on():
        return None
    hit = _BY_MESH.get(id(mesh))
    if hit is None or hit.mesh is not mesh:
        hit = _BY_MESH[id(mesh)] = ChunkScalars(mesh)
    return hit
