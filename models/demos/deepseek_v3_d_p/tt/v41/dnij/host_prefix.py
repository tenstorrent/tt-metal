# SPDX-License-Identifier: Apache-2.0
"""Experimental dnij H2-only retention: each full encoder chunk is an independent restore unit."""

import functools
import os
import time

import torch

import ttnn
from models.demos.common.prefill.prefix_reuse import DEFAULT_CHAIN_SEED, ChunkStore, chain_hash

# DS41F-0183 bulk restore (12-03): a restored chunk used to upload each of its ~70 pieces on its own to EVERY chip
# (ReplicateTensorToMesh: ~2,300 host -> device writes, ~620 MiB per 5,120-token chunk; 67-68 ms, 78 % of the serving
# runner's time at C32). Now its pieces go up as one batch per row width, each chip taking 1/32 of the batch (one sharded
# upload), then a fabric all_gather over the TP axis and the SP axis makes the same replicated rows on every chip, and each
# piece is sliced out of it on the device: the write / export / ring path downstream is unchanged and gets the same bytes.
# DNIJ_RESTORE_BULK=0: the old per-piece path. DNIJ_RESTORE_GATHER=0: one batch, replicated upload (no gather; the A/B
# middle). DNIJ_RESTORE_CHECK=1: every bulk piece compared on every chip with the old path's upload (slow; device tests).
ENV_BULK, ENV_GATHER, ENV_CHECK = "DNIJ_RESTORE_BULK", "DNIJ_RESTORE_GATHER", "DNIJ_RESTORE_CHECK"
# DS41F-0183 deferred window work (12-03 20:0x): a restored chunk's window rings, snapshots and window export are needed only
# by the NEXT computed chunk and by the burst's seal -- tt-d-gen migrates the window rows (the first row_base rows of a
# layer, below the stream floor) ONCE, at finish_burst (engine/src/kv_manager_clients/kvm_client.cpp finish_burst +
# stream_floor, DS41F-0161), and a restored chunk is never a burst's last chunk. A next restored chunk at its end rewrites
# the same rows (full 5,120-token chunks end on a multiple of 256: the same export ring rows, the whole 192-row private
# ring, all 128 snapshot rows), so its window work is dropped; anything else on the slot materializes it first.
# DNIJ_RESTORE_DEFER=0: the window work on every restored chunk (lean restore 3).
ENV_DEFER = "DNIJ_RESTORE_DEFER"
# DS41F-0178 (12-05) device-resident records: keep each restored record's SHARDED upload (per row width: chip (r, c) holds its
# 1 / (rs cs) of the batch, ~0.9 MiB a 5,120-token chunk per chip) in DRAM, keyed by the record's chain hash, LRU within this
# many MiB PER CHIP. A repeat restore of the record skips the host batch build and the PCIe upload (~10 of the 18.5 ms a chunk,
# round 5) and runs only the fabric gathers, slices and their writers. The cached shard is the very tensor a fresh upload of the
# same host rows makes, and nothing writes to it (the gathers only read). 0 = off (as before). Fabric (gather) path only.
ENV_DEVCACHE = "DNIJ_RESTORE_DEVCACHE_MIB"
# DS41F-0178 (12-05) deferred capture: a computed chunk's capture used to read each KV source's rows back to the host INSIDE the chunk
# (8 blocking to_torch from the write taps), so the host waited for the device mid-chunk and dispatch never ran ahead (captured encoder
# chunks: issue 129 ms, sync 0 in serving). DNIJ_CAPTURE_DEFER=1: the tap keeps an on-device clone and the reads happen after the whole
# chunk is issued. The bytes captured are the same rows (a device copy, then the same read). 0 = as before.
ENV_CAPDEFER = "DNIJ_CAPTURE_DEFER"
# DS41F-0178 (12-05) batched capture read-back (needs DNIJ_CAPTURE_DEFER=1): the deferred capture still read its 8 clones one
# blocking to_torch at a time, then each window layer's ring owners one blocking to_torch per chip (py-spy on the serving
# runner: 44 + 9 ms a captured chunk, each read a command-queue round trip). DNIJ_CAPTURE_BATCH=1: every one of those reads is
# ENQUEUED (non-blocking cpu_shards of the same shards: the clones' first device, each ring's owner chips), the mesh is
# synchronized ONCE, and the same host rows are assembled from them. 0 = as before. DNIJ_CAPTURE_BATCH_CHECK=1 (device tests):
# each batched piece is compared with the old path's read of the same device tensor, and a mismatch raises.
ENV_CAPBATCH, ENV_CAPBATCH_CHECK = "DNIJ_CAPTURE_BATCH", "DNIJ_CAPTURE_BATCH_CHECK"
ENV_LAZY = "DNIJ_RESTORE_LAZY"  # 1: a restore's export-carry halves built on a device record cache miss only (_Lazy); 0 = as before
ENV_CAPTIME = "DNIJ_CAPTURE_TIMING"  # 1: a log line a captured chunk with its read-back time (diagnosis; no extra sync)
ENV_PROFILE = (
    "DNIJ_RESTORE_PROFILE"  # 1: fenced per-stage restore timings, one log line a restore (diagnosis only: adds syncs)
)
# DS41F-0178 (12-14) cone capture: a burst's decoder-cone chunks (all 40 layers) were never captured, so when the final chunk is
# shorter than the 2,541-token cone, the full on-grid chunk before it (also a cone chunk) was recomputed by the conversation's
# next turn, where it is an ordinary encoder chunk (MEASURED 12-14: 1.37 cone chunks per AgentX request). DNIJ_CAPTURE_CONE=1:
# such a chunk (full, chained, not the burst's last) is CAPTURED after it is computed -- its record holds only what an encoder
# chunk's holds (the sources' rows and the encoder layers' window rings), which a cone chunk computes the same way -- and is
# never RESTORED as a cone chunk (a restore skips the decoder layers). 0 = as before. The device test compares a third turn
# restored from such a record with the same turn computed cold, every exported byte.
ENV_CONE = "DNIJ_CAPTURE_CONE"
# DS41F-0178 (12-14) restore keys by chip: a restored chunk's index keys went to the export as one slice + fill per 512-row
# interleave block (5 a chunk at ratio 2: kv_export._write_idx_blocks), though they land in only two contiguous runs, one a
# chip. DNIJ_RESTORE_XK=1: the record's keys, reordered on the host chip by chip (kv_export.idx_chip_order), ride in the bulk
# upload and are written with one fill a chip (kv_export._write_keys_runs): 2 x (slice + fill) instead of 5 x, the same bytes.
# Only where the block path would run (start / ratio not 2 x 512-aligned); the aligned case keeps its 2-write path.
ENV_XK = "DNIJ_RESTORE_XK"


class _Stages:
    """Fenced stage timer (ENV_PROFILE): mark(name) synchronizes the mesh and charges the time since the last mark."""

    def __init__(self, mesh):
        self.mesh, self.on = mesh, _flag(ENV_PROFILE, "0")
        self.t, self.spans = None, []
        if self.on:
            ttnn.synchronize_device(mesh)
            self.t = time.perf_counter()

    def mark(self, name):
        if self.on:
            ttnn.synchronize_device(self.mesh)
            now = time.perf_counter()
            self.spans.append((name, (now - self.t) * 1e3))
            self.t = now

    def log(self, what):
        if self.on and self.spans:
            from loguru import logger

            tot = sum(ms for _, ms in self.spans)
            logger.info(f"[dnij prof] {what} total {tot:.1f} ms: " + " ".join(f"{n} {ms:.1f}" for n, ms in self.spans))


def _flag(name: str, default: str) -> bool:
    v = os.environ.get(name, default)
    if v not in ("0", "1"):
        raise ValueError(f"{name}={v!r}: 0 or 1")
    return v == "1"


def _model_tt():
    """Their model's capped-grid helpers and collectives (None under the CPU stub: no mesh, no fabric)."""
    if not hasattr(ttnn, "ShardTensor2dMesh"):  # (the CPU stub: their modules import but their device calls fail)
        return None
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import ccl, cores
    except Exception:  # (the CPU stub has no ttnn.bringup / mesh)
        return None
    return ccl, cores


def _log_dram(mesh) -> None:
    """One log line: the mesh's DRAM per bank (total / allocated / free / largest free block), read-only. CPU stub: nothing."""
    if _model_tt() is None:
        return
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        fields = {k: getattr(v, k) for k in dir(v) if not k.startswith("_") and isinstance(getattr(v, k), (int, float))}
        from loguru import logger

        logger.info(f"[dnij host-prefix] DRAM memory view: {fields}")
    except Exception as e:  # (diagnosis only: never fail the runtime on it)
        from loguru import logger

        logger.warning(f"[dnij host-prefix] DRAM memory view unavailable: {type(e).__name__}: {e}")


class _DevCache:
    """LRU of sharded record uploads (ENV_DEVCACHE): key (record hash, width) -> (device part tensor, bytes per chip)."""

    def __init__(self, budget_per_chip: int):
        from collections import OrderedDict

        self.budget, self.used, self.d = int(budget_per_chip), 0, OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        v = self.d.get(key)
        if v is not None:
            self.d.move_to_end(key)
            self.hits += 1
            return v[0]
        self.misses += 1
        return None

    def put(self, key, t, nbytes: int) -> bool:
        if nbytes > self.budget:
            return False
        while self.used + nbytes > self.budget and self.d:
            _, (old, b) = self.d.popitem(last=False)
            ttnn.deallocate(old)
            self.used -= b
            self.evictions += 1
        self.d[key] = (t, int(nbytes))
        self.used += int(nbytes)
        return True

    def clear(self):
        for t, _ in self.d.values():
            if t.is_allocated():
                ttnn.deallocate(t)
        self.d.clear()
        self.used = 0

    def stats(self) -> str:
        return (
            f"hits {self.hits} misses {self.misses} evictions {self.evictions}, {len(self.d)} shards, "
            f"{self.used / 2**20:.0f} of {self.budget / 2**20:.0f} MiB per chip"
        )


@functools.lru_cache(maxsize=4096)
def _chip_order(e0: int, kn: int, ic: int, S2: int):
    """kv_export.idx_chip_order as a long tensor, memoized (DS41F-0178 12-15: built every restore it cost ~0.1-0.2 ms a
    source on the host, ~0.8 ms of a 6 ms paged restore; the permutation depends on the chunk's place only). Read-only.
    """
    from models.demos.deepseek_v3_d_p.tt.v41.kv_export import idx_chip_order

    return torch.tensor(idx_chip_order(e0, kn, ic, S2), dtype=torch.long)


class _Lazy:
    """A host row block built only if it is needed (DNIJ_RESTORE_LAZY, DS41F-0178 12-13): ``shape`` without the copy. A
    device record cache hit reads only the blocks' row counts, so the export carries' chip-major halves (a permute +
    copy of every source's entry rows, ~0.35 ms a restored chunk on the serving runner, py-spy) are made on a miss only.
    """

    __slots__ = ("shape", "_fn")

    def __init__(self, shape, fn):
        self.shape, self._fn = torch.Size(shape), fn

    def get(self):
        t = self._fn()
        if tuple(t.shape) != tuple(self.shape):
            raise RuntimeError(f"host prefix: a lazy block made {tuple(t.shape)}, expected {tuple(self.shape)}")
        return t


def _replicated(mesh, hosts: list, width: int, prof=None, cache=None, key=None):
    """Host row blocks [n_i, width] -> ONE device tensor [1, 1, R, width] bf16 ROW_MAJOR, the same rows on every chip,
    and each block's first row. On a mesh with the fabric collectives: a sharded upload (chip (r, c) gets rows
    [(r cs + c) per, + per)) + all_gather over the TP axis then the SP axis (dim 2, a data move: exact)."""
    total = sum(int(h.shape[0]) for h in hosts)
    tt = _model_tt()
    shape = tuple(int(x) for x in getattr(mesh, "shape", ()) or ()) if tt is not None else ()
    rs, cs = shape if len(shape) == 2 else (1, 1)
    gather = tt is not None and rs * cs > 1 and _flag(ENV_GATHER, "1")
    g = rs * cs if gather else 1
    per = -(-total // g)
    cached = None
    if gather and cache is not None and key is not None:
        cached = cache.get(key)
        if (
            cached is not None
        ):  # (ENV_DEVCACHE hit: no host batch, no upload; the offsets are the host blocks' prefix sums)
            offs, o = [], 0
            for h in hosts:
                offs.append(o)
                o += int(h.shape[0])
    if cached is None:
        flat = torch.empty(g * per, width, dtype=torch.bfloat16)
        offs, o = [], 0
        for h in hosts:
            n = int(h.shape[0])
            flat[o : o + n] = h.get() if isinstance(h, _Lazy) else h
            offs.append(o)
            o += n
        flat[o:].zero_()  # (only the padding: every other row is written above)
    if prof is not None:
        prof.mark(f"flat{width}")
    if not gather:
        t = ttnn.from_torch(
            flat.view(1, 1, g * per, width),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        return t, offs
    ccl, cores = tt
    keep = False
    if cached is not None:
        part = cached
        keep = True
    else:
        part = cores.from_torch(
            flat.view(rs, 1, cs * per, width),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rs, cs), dims=(0, 2)),
        )
        if cache is not None and key is not None:
            keep = cache.put(key, part, per * width * 2)  # (bf16 rows: per x width x 2 B on each chip)
    if prof is not None:
        prof.mark(f"upload{width}")
    try:
        row = ccl.all_gather(part, dim=2, cluster_axis=1)  # [1, 1, cs per, width]: this mesh row's blocks
    finally:
        if not keep:
            ccl.dealloc(part)
    try:
        full = ccl.all_gather(row, dim=2, cluster_axis=0)  # [1, 1, rs cs per, width]: every block, in order
    finally:
        ccl.dealloc(row)
    if prof is not None:
        prof.mark(f"gather{width}")
    return full, offs


def _rows(full, lo: int, hi: int, shape: tuple):
    """Device rows [lo, hi) of ``full`` as a tensor of ``shape`` (the old path's upload shape)."""
    tt = _model_tt()
    kw = {"sub_core_grids": tt[1].sub_cores(full)} if tt is not None else {}
    width = int(full.shape[-1])
    t = ttnn.slice(full, [0, 0, lo, 0], [1, 1, hi, width], memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
    if tuple(int(x) for x in t.shape) != tuple(shape):
        t2 = ttnn.reshape(t, list(shape), **kw)
        if t2 is not t:
            ttnn.deallocate(t)
        t = t2
    return t


def _same_on_every_chip(a, b) -> bool:
    da, db = ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)
    return len(da) == len(db) and all(torch.equal(ttnn.to_torch(x), ttnn.to_torch(y)) for x, y in zip(da, db))


class HostPrefix:
    @classmethod
    def configured(cls, rt):
        mb = int(os.environ.get("DNIJ_HOST_PREFIX_MIB", "0"))
        if mb == 0:
            return None
        if mb < 0 or rt.windows != "every" or rt.export != "on" or rt.skip_mode != "exact":
            raise ValueError("host prefix needs positive MiB, exact, DNIJ_EXPORT=on, DNIJ_EXPORT_WINDOWS=every")
        return cls(rt, mb << 20)

    def __init__(self, rt, budget):
        self.rt, self.budget = rt, budget
        self.kv = None
        self.stamp = 0
        self.reused = {}
        self.chain = {}
        self.capture = None
        self.failed = set()
        self.active_end = {}
        self.pending = {}  # slot -> the last restored chunk's deferred window work (ENV_DEFER)
        self.deferred = {"dropped": 0, "materialized": 0}
        self._capdefer = _flag(ENV_CAPDEFER, "0")
        self._capbatch = _flag(ENV_CAPBATCH, "0")
        if self._capbatch and not self._capdefer:
            raise ValueError(f"{ENV_CAPBATCH}=1 batches the deferred capture's reads: it needs {ENV_CAPDEFER}=1")
        self._capbatch_check = _flag(ENV_CAPBATCH_CHECK, "0")
        self._captime = _flag(ENV_CAPTIME, "0")
        self.capture_dev = {}
        self._cone = _flag(ENV_CONE, "0")
        self._xk = _flag(ENV_XK, "0")
        self.cone = {"captured": 0}  # cone chunks admitted to the store (ENV_CONE)
        self.xk_written = 0  # ENV_XK: source key pieces written one fill a chip (consumed by the tap)
        mib = int(os.environ.get(ENV_DEVCACHE, "0"))
        self.devcache = _DevCache(mib << 20) if mib > 0 else None
        self._devcache_logged = 0
        # DS41F-0178 #1 DNIJ_RESTORE_PAGES (restore_pages.py): slot caches from a device record of their pages
        from . import restore_pages

        self._pages = restore_pages.enabled() and self.devcache is not None
        self.pages = {"hit": 0, "miss": 0, "captured": 0, "full": 0, "fallback": 0, "xpaged": 0}

    def bind(self, kv):
        # Identity is the live runtime + allocation, not a path or a guessed model name. No persistent/shared cache.
        if self.kv is not kv:
            self.kv = kv
            self.chain.clear()
            self.reused.clear()
            self.failed.clear()
            self.active_end.clear()
            self.pending.clear()
            if self.devcache is not None:
                self.devcache.clear()  # (records belong to the store being replaced)
            self.store = ChunkStore(self.budget, tip_budget_bytes=0, tag="dnij-host-prefix")
            _log_dram(
                self.rt.mesh_device
            )  # (sizing a device-resident record cache: one read-only query a new allocation)

    def flush(self, slot) -> None:
        """Materialize the slot's deferred window work, if any (before anything but a contiguous restore touches it)."""
        pend = self.pending.pop(slot, None)
        if pend is not None:
            self._materialize(slot, pend)

    def _materialize(self, slot, pend) -> None:
        rt = self.rt
        kv, end, wparts = pend["kv"], pend["end"], pend["parts"]
        st = rt.inner.state(kv.their, slot)
        wins = [i for i in rt.layer_ids if i not in rt.decoder_set]
        prof = _Stages(rt.mesh_device)
        dev = self._bulk(st, wparts, 0, wins, end, entries=False, prof=prof) if _flag(ENV_BULK, "1") else None
        xw = {key: dev.pop(key) for key in [key for key in (dev or {}) if isinstance(key, tuple)]}
        try:
            for k, i in enumerate(wins):
                c = st.window[i]
                c.truncate(None)
                if dev is not None:
                    c.load_host(wparts[k], end - 192, up=dev.pop(k))
                else:
                    c.load_host(wparts[k], end - 192)
            prof.mark("rings")
            if xw:
                rt._export_windows_restored(st, slot, end, kv.export, xw)
            else:
                rt._export_windows(st, slot, end, True, False, kv.export)
            prof.mark("export_win")
        finally:
            for t in [*xw.values(), *(dev or {}).values()]:
                if t.is_allocated():
                    ttnn.deallocate(t)
        self.deferred["materialized"] += 1
        prof.log(f"materialize end={end}")

    def source(self, layer, kind, rows):
        if self.capture is not None:
            if self._capdefer:
                self.capture_dev[layer, kind] = ttnn.clone(
                    rows, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )  # (device copy, DRAM; read after the chunk is issued)
            else:
                self.capture[layer, kind] = ttnn.to_torch(ttnn.get_device_tensors(rows)[0]).clone()

    def _drain_capture(self, keep=True):
        """ENV_CAPDEFER: read the deferred clones back (keep) or just free them (an error / abort)."""
        try:
            for k, t in self.capture_dev.items():
                if keep and self.capture is not None:
                    self.capture[k] = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).clone()
        finally:
            for t in self.capture_dev.values():
                if t.is_allocated():
                    ttnn.deallocate(t)
            self.capture_dev.clear()

    def abort(self, slot):
        self.pending.pop(slot, None)
        self.failed.add(slot)
        self.chain.pop(slot, None)
        self.reused.pop(slot, None)
        # A late synchronize failure must not expose an entry admitted by this chunk.
        self.store = ChunkStore(self.budget, tip_budget_bytes=0, tag="dnij-host-prefix")

    def run(self, inp, kv, slot, start, end, last, burst_last):
        rt = self.rt
        self.bind(kv)
        if start == 0:
            self.stamp += 1
            self.chain[slot] = (0, DEFAULT_CHAIN_SEED, self.stamp)
            self.reused[slot] = 0
            self.failed.discard(slot)
        elif slot in self.failed:
            raise RuntimeError("partial prefix operation: restart request at zero")
        elif self.active_end.get(slot) != start:
            self.reused[slot] = 0
            self.chain.pop(slot, None)
        if burst_last is False:
            self.active_end[slot] = end
        else:
            self.active_end.pop(slot, None)
        prev = self.chain.pop(slot, None)
        # Never skip a decoder-cone, ragged, unmarked or pin-producing chunk. The pin is a different working carry.
        chained = bool(
            prev
            and prev[0] == start
            and burst_last is False
            and end - start == rt.chunk_size
            and rt.chunk_size >= 192
            and not end % 128
            and end < rt.max_seq_len - rt.chunk_size
        )
        eligible = chained and last is False
        cone = chained and last is True and self._cone  # ENV_CONE: computed as ever, then captured; never restored
        if not (eligible or cone):
            self.flush(slot)
            rt._compute(inp, kv, slot, start, end, last, burst_last)
            return False
        _, parent, stamp = prev
        ids = rt.inner._host_ids(inp, start, end)[: end - start].to(torch.int32).contiguous()
        if ids.numel() != end - start:
            raise ValueError("incomplete host token IDs")
        h = chain_hash(parent, ids)
        entry = self.store.get(h)
        if entry is not None and (entry.parent != parent or entry.start != start or not torch.equal(entry.tokens, ids)):
            # Hash collision or corrupt metadata. Compute without admitting descendants.
            self.flush(slot)
            rt._compute(inp, kv, slot, start, end, last, burst_last)
            return False
        hit = eligible and entry is not None and self.reused.get(slot) == start
        try:
            if hit:
                self._restore(kv, slot, start, end, ids, self.store.rows(entry), key=h)
                self.store.touch(h, stamp)
                self.reused[slot] = end
            else:
                self.capture = {} if entry is None and self.store.no_chunks is None else None
                self.flush(slot)
                rt._compute(inp, kv, slot, start, end, last, burst_last)
                t_cap = time.perf_counter()
                if self.capture is not None and self._capbatch:
                    parts = self._capture_batched(kv, slot, end)
                    if parts is None:
                        return False  # cannot vouch for a complete private carry
                    self._capture_timed(t_cap, start, end, "batched")
                    self.store.put(h, parent, start, end, ids, parts, stamp)
                    self.cone["captured"] += int(cone)
                    self._pages_put(kv, slot, start, end, h)
                    self.chain[slot] = (end, h, stamp)
                    return hit
                if self.capture_dev:
                    self._drain_capture()
                if self.capture is not None:
                    st = rt.inner.state(kv.their, slot)
                    parts = [self.capture[i, k] for i in rt.sources for k in ("ckv", "key")]
                    for i in rt.layer_ids:
                        if i not in rt.decoder_set:
                            c = st.window[i]
                            if c.snap_missing is not None or not c.ring.holds(end - 192, end):
                                return False  # cannot vouch for a complete private carry
                            parts.append(c._ring_natural(end - 192, end))
                    self._capture_timed(t_cap, start, end, "blocking" if self._capdefer else "inline")
                    self.store.put(h, parent, start, end, ids, parts, stamp)
                    self.cone["captured"] += int(cone)
                    self._pages_put(kv, slot, start, end, h)
            self.chain[slot] = (end, h, stamp)
            return hit
        finally:
            if self.capture_dev:
                self._drain_capture(keep=False)
            self.capture = None

    def _capture_timed(self, t0, start, end, how) -> None:
        """ENV_CAPTIME: one log line a captured chunk, the host time from the end of the chunk's dispatch until its record's
        pieces are on the host (no extra sync: the reads wait out the chunk's device work either way)."""
        if self._captime:
            from loguru import logger

            logger.info(
                f"[dnij host-prefix] capture [{start}, {end}) read-back {(time.perf_counter() - t0) * 1e3:.1f} ms ({how})"
            )

    def _capture_batched(self, kv, slot, end):
        """ENV_CAPBATCH: the record's pieces, in ``run``'s order (each source's ckv and key rows, then each window layer's
        last 192 ring rows in natural order), from enqueued reads and ONE mesh synchronize. None if a window layer cannot
        vouch for its private carry (nothing read; run's finally frees the clones)."""
        rt = self.rt
        st = rt.inner.state(kv.their, slot)
        wins = []
        for i in rt.layer_ids:
            if i not in rt.decoder_set:
                c = st.window[i]
                if c.snap_missing is not None or not c.ring.holds(end - 192, end):
                    return None
                wins.append(c)
        pend = {}
        for key, t in self.capture_dev.items():
            (pend[key],) = t.cpu_shards([t.device_coords()[0]], blocking=False)  # (get_device_tensors(t)[0]'s shard)
        fins = [c._ring_natural_start(end - 192, end) for c in wins]
        ttnn.synchronize_device(rt.mesh_device)  # (every read above is complete after this)
        for key, hst in pend.items():
            self.capture[key] = ttnn.to_torch(hst).clone()
        rings = [f() for f in fins]
        if self._capbatch_check:
            for key, t in self.capture_dev.items():
                if not torch.equal(ttnn.to_torch(ttnn.get_device_tensors(t)[0]), self.capture[key]):
                    raise RuntimeError(f"host prefix batched capture: piece {key} differs from the blocking read")
            for n, (c, r) in enumerate(zip(wins, rings)):
                if not torch.equal(c._ring_natural(end - 192, end), r):
                    raise RuntimeError(
                        f"host prefix batched capture: window layer #{n}'s ring differs from the blocking read"
                    )
        return [self.capture[i, k] for i in rt.sources for k in ("ckv", "key")] + rings

    def _upload_one(self, part):
        """The old path's upload of one piece: its own replicated from_torch."""
        return ttnn.from_torch(
            part,
            device=self.rt.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.rt.mesh_device),
        )

    def _export_carries(self, parts, nkv, wins, entries=True, windows=True, lazy=False, end=None):
        """DS41F-0183 lean restore 2: the window export's input for each restored window layer, prepared on the host --
        the record's ring rows [end - 128, end) (natural order, ``_ring_natural``'s last 128 rows) are exactly the 128-row
        carry the export reads back from their snapshot after ``write_snapshot``. swa layers: the carry as is, key
        ("xs", layer); csa layers under CP2: kv_export._chip_major(carry, 8)'s two 64-row halves (a row permutation),
        keys ("xc", layer, half). Empty (the old device path) off the device, without CP2, or if the runtime has no
        ``_export_windows_restored``."""
        rt = self.rt
        if getattr(rt, "_export_windows_restored", None) is None or _model_tt() is None:
            return []
        from models.demos.deepseek_v3_d_p.tt.v41.kv_export import cp2_split, index_split_chunk

        if not cp2_split():
            return []
        out = []
        xe_on = _flag("DNIJ_RESTORE_XE", "1") and entries  # (bisect switch for lean 3)
        xw_on = _flag("DNIJ_RESTORE_XW", "1") and windows  # (bisect switch for lean 2)
        for j, i in enumerate(
            rt.sources if xe_on else []
        ):  # lean restore 3: each source's entry rows, chip-major halves
            p = parts[2 * j]
            n, w = int(p.shape[-2]), int(p.shape[-1])
            if w != 512 or n % 16:
                return []
            if self._xk and end is not None:  # ENV_XK: the source's keys in the export's chip order (block path only)
                kp = parts[2 * j + 1]
                kn, kw = int(kp.shape[-2]), int(kp.shape[-1])
                ratio, ic = rt.chunk_size // kn, index_split_chunk()
                e0, S2 = (end - rt.chunk_size) // ratio, self.kv.export.max_seq_len // ratio // 2
                if kw == 128 and kn * ratio == rt.chunk_size and not (e0 % (2 * ic) == 0 and kn % (2 * ic) == 0):
                    oa = (int(e0), int(kn), int(ic), int(S2))  # (12-15: the order is memoized, made on a miss only)

                    def keys(kp=kp, kn=kn, kw=kw, oa=oa):
                        return kp.reshape(kn, kw).index_select(0, _chip_order(*oa)).contiguous()

                    out.append((("xk", i), _Lazy((kn, kw), keys) if lazy else keys()))
            if lazy:  # (DNIJ_RESTORE_LAZY: the same halves, made by _replicated only on a device record cache miss)

                def half(c, p=p, n=n):
                    return p.reshape(n // 16, 2, 8, 512).permute(1, 0, 2, 3)[c].reshape(n // 2, 512).contiguous()

                out += [(("xe", i, c), _Lazy((n // 2, 512), lambda c=c, half=half: half(c))) for c in (0, 1)]
                continue
            halves = p.reshape(n // 16, 2, 8, 512).permute(1, 0, 2, 3).reshape(2, n // 2, 512)
            out += [(("xe", i, 0), halves[0].contiguous()), (("xe", i, 1), halves[1].contiguous())]
        for idx, i in enumerate(wins if xw_on else []):
            p = parts[nkv + idx]
            if tuple(p.shape) != (192, 512):
                return []  # (an unexpected record shape: the device path)
            carry = p[64:192]
            if rt.cfg.role(i).mode == "swa":
                out.append((("xs", i), carry.contiguous()))
            else:
                halves = carry.reshape(8, 2, 8, 512).permute(1, 0, 2, 3).reshape(2, 64, 512)
                out += [(("xc", i, 0), halves[0].contiguous()), (("xc", i, 1), halves[1].contiguous())]
        return out

    def _bulk(self, st, parts, nkv, wins, end, entries=True, prof=None, rec=None) -> dict:
        """{piece index: device tensor}: every piece of a record in one batch per row width (module comment). The KV
        pieces keep their shape; a window piece becomes its ring's ``ring_upload_rows`` arrangement [1, 1, RING, 512].
        """
        groups = {}  # width -> [(piece index, host rows [n, width] bf16, device shape)]
        for k, p in enumerate(parts):
            if k < nkv:
                h, shape = p.reshape(-1, p.shape[-1]), tuple(p.shape)
            else:
                if p.dtype != torch.bfloat16:
                    raise ValueError(f"host prefix: window piece {k} is {p.dtype}, the record keeps bf16 rows")
                ring = type(st.window[wins[k - nkv]]).ring_upload_rows(p, end - 192, dtype=torch.bfloat16)
                h, shape = ring, (1, 1) + tuple(ring.shape)
            if h.dtype != torch.bfloat16:  # (records hold bf16 rows: _ring_natural / the writer taps' bf16 rows_rm)
                raise ValueError(f"host prefix: piece {k} is {h.dtype}; the bulk batch is bf16")
            groups.setdefault(int(h.shape[-1]), []).append((k, h, shape))
        lazy = rec is not None and self.devcache is not None and _flag(ENV_LAZY, "0")
        for key, rows in self._export_carries(
            parts, nkv, wins, entries=entries, windows=len(parts) > nkv, lazy=lazy, end=end
        ):
            groups.setdefault(int(rows.shape[-1]), []).append((key, rows, (1, 1) + tuple(rows.shape)))
        check = _flag(ENV_CHECK, "0")
        dev = {}
        try:
            for width, items in groups.items():
                if prof is not None:
                    prof.mark("prep")
                full, offs = _replicated(
                    self.rt.mesh_device,
                    [h for _, h, _ in items],
                    width,
                    prof,
                    cache=self.devcache,
                    key=(
                        None if rec is None else (rec, width, len(items))
                    ),  # (NOT `key`: the export-carry loop above rebinds it)
                )
                try:
                    for (k, h, shape), o in zip(items, offs):
                        dev[k] = _rows(full, o, o + int(h.shape[0]), shape)
                        if check and not isinstance(k, tuple):  # (export carries: the fixture byte-compares the export)
                            ref = self._upload_one(h.reshape(shape))
                            try:
                                if not _same_on_every_chip(dev[k], ref):
                                    raise RuntimeError(
                                        f"host prefix bulk restore: piece {k} differs from the per-piece upload"
                                    )
                            finally:
                                ttnn.deallocate(ref)
                finally:
                    ttnn.deallocate(full)
                if prof is not None:
                    prof.mark(f"slices{width}")
        except BaseException:
            for t in dev.values():
                ttnn.deallocate(t)
            raise
        return dev

    def _restore(self, kv, slot, start, end, ids, parts, key=None):
        pass

        rt = self.rt
        st = rt.inner.state(kv.their, slot)
        rt.model.state = st
        if start == 0:
            kv.export.zero_slot(slot)
            rt._dec_from[slot] = None
            rt.model._req = 0
        rt._install_taps(st, slot)
        # Re-run the writers from the unquantized natural-order rows. This repopulates private slabs, index scoring
        # copies, mirrors and the public export, including its CP2 transform. No readback of lossy exported keys.
        parts = list(parts)
        nkv = 2 * len(rt.sources)
        wins = [i for i in rt.layer_ids if i not in rt.decoder_set]
        if len(parts) != nkv + len(wins):
            raise ValueError(f"host prefix: a record of {len(parts)} pieces, the model needs {nkv} + {len(wins)}")
        defer = _flag(ENV_DEFER, "1")
        prof = _Stages(rt.mesh_device)
        pend = self.pending.pop(slot, None)
        if pend is not None:
            if pend["end"] == start and defer:
                self.deferred["dropped"] += 1  # (this chunk's window work, now or deferred, rewrites the same rows)
            else:
                self._materialize(slot, pend)
        if defer:  # the window pieces wait in host memory (copied: the store may reuse the record's arena slot)
            self.pending[slot] = {"kv": kv, "end": end, "parts": [p.clone() for p in parts[nkv:]]}
        kparts = parts[:nkv] if defer else parts
        prof.mark("flush_pending")
        recs = self._pages_get(key, st) if (self._pages and defer and key is not None) else None
        if recs is not None and self._restore_paged(st, kv, slot, start, end, ids, parts, nkv, recs, key, prof):
            prof.log(f"restore [{start}, {end}) paged")
            self._log_devcache()
            return
        rec = None if self._pages else key  # (paged: no old-style device records; this chunk's pages are kept below)
        dev = self._bulk(st, kparts, nkv, wins, end, prof=prof, rec=rec) if _flag(ENV_BULK, "1") else None
        self._log_devcache()
        xw = {key: dev.pop(key) for key in [key for key in (dev or {}) if isinstance(key, tuple)]}
        xe = {}
        for key in [key for key in xw if key[0] == "xe"]:
            xe.setdefault(key[1], [None, None])[key[2]] = xw.pop(key)
        xk = {key[1]: xw.pop(key) for key in [key for key in xw if key[0] == "xk"]}  # ENV_XK
        try:
            nxk = len(xk)
            self._restore_writes(rt, st, kv, slot, start, end, ids, parts, nkv, dev, xe, defer, prof, xk=xk)
            if self._pages and defer and key is not None:  # (a page miss: keep this chunk's pages for next time)
                self._pages_put(kv, slot, start, end, key)
            self.xk_written += nxk - len(xk)  # (the key tap POPS what it writes: ctx.host_key is this dict)
            if defer:
                pass  # (window rings, snapshots and the window export: self.pending[slot])
            elif xw:
                rt._export_windows_restored(st, slot, end, kv.export, xw)
            else:
                rt._export_windows(st, slot, end, True, False, kv.export)
            prof.mark("export_win")
        finally:
            for t in [*xw.values(), *(t for pair in xe.values() for t in pair), *xk.values()]:  # (an error part way)
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        prof.log(f"restore [{start}, {end}) defer={int(defer)}")

    def _log_devcache(self) -> None:
        """The device record cache's stats line (and the page counters) every 256 lookups, on either restore path."""
        if self.devcache is not None and self.devcache.hits + self.devcache.misses >= self._devcache_logged + 256:
            from loguru import logger

            self._devcache_logged = self.devcache.hits + self.devcache.misses
            logger.info(f"[dnij host-prefix] device record cache: {self.devcache.stats()}; pages {self.pages}")

    def _pages_put(self, kv, slot, start, end, h) -> None:
        """DNIJ_RESTORE_PAGES: the chunk's slot-cache pages (just written by a computed chunk or an old-path restore)
        into the device record cache under ("pg", h, page class)."""
        if not self._pages:
            return
        from . import restore_pages

        st = self.rt.inner.state(kv.their, slot)
        classes = {restore_pages._cls(t) for _, t in restore_pages.targets(self.rt, st)}
        if all(("pg", h, k) in self.devcache.d for k in classes):
            return  # (already held: a fallback restore of a chunk whose pages are there)
        for k in classes:  # (a partial set, a class evicted: drop the rest, capture anew)
            old = self.devcache.d.pop(("pg", h, k), None)
            if old is not None:
                self.devcache.used -= old[1]
                ttnn.deallocate(old[0])
        recs = restore_pages.capture(self.rt, st, start, end)
        ok = True
        for k, (t, nb) in recs.items():
            if not (ok and self.devcache.put(("pg", h, k), t, nb)):
                ok = False
                ttnn.deallocate(t)
        self.pages["captured" if ok else "full"] += 1

    def _pages_get(self, h, st):
        """{page class: record tensor} of chunk ``h`` when every class is in the device record cache, else None."""
        from . import restore_pages

        classes = sorted({restore_pages._cls(t) for _, t in restore_pages.targets(self.rt, st)})
        if any(("pg", h, k) not in self.devcache.d for k in classes):
            self.pages["miss"] += 1
            return None
        self.pages["hit"] += 1
        return {k: self.devcache.get(("pg", h, k)) for k in classes}

    def _export_groups(self, st, parts, nkv, end, rec=None) -> dict:
        """{width: [(key, host rows, device shape)]} of the export's pieces: each source's CP2 entry halves ("xe", layer, c),
        its keys in the export's chip order ("xk", layer; DNIJ_RESTORE_XK) or else its natural keys ("nk", layer)."""
        lazy = rec is not None and self.devcache is not None and _flag(ENV_LAZY, "0")
        carries = self._export_carries(parts, nkv, [], entries=True, windows=False, lazy=lazy, end=end)
        groups = {}
        for key, rows in carries:
            groups.setdefault(int(rows.shape[-1]), []).append((key, rows, (1, 1) + tuple(rows.shape)))
        have = {k[1] for k, _ in carries if k[0] == "xk"}
        for j, i in enumerate(self.rt.sources):
            if i not in have:
                p = parts[2 * j + 1]
                groups.setdefault(int(p.shape[-1]), []).append((("nk", i), p.reshape(-1, p.shape[-1]), tuple(p.shape)))
        return groups

    def _gather_export(self, st, parts, nkv, end, prof=None, rec=None) -> dict:
        """DNIJ_RESTORE_XPAGES: {width: (gathered buffer, {key: (first row, rows)})} -- _bulk_export without the slices
        (restore_pages.export_paged copies the pages straight out of the buffers). Same device record cache keys."""
        out = {}
        try:
            for width, items in self._export_groups(st, parts, nkv, end, rec=rec).items():
                full, offs = _replicated(
                    self.rt.mesh_device,
                    [h for _, h, _ in items],
                    width,
                    prof,
                    cache=self.devcache,
                    key=None if rec is None else (rec, width, len(items), "x"),
                )
                out[width] = (full, {k: (o, int(h.shape[0])) for (k, h, _), o in zip(items, offs)})
        except BaseException:
            for full, _ in out.values():
                ttnn.deallocate(full)
            raise
        return out

    def _bulk_export(self, st, parts, nkv, end, prof=None, rec=None) -> dict:
        """DNIJ_RESTORE_PAGES: ``_bulk`` of the export's pieces only (``_export_groups``), one device tensor a piece."""
        dev = {}
        try:
            for width, items in self._export_groups(st, parts, nkv, end, rec=rec).items():
                full, offs = _replicated(
                    self.rt.mesh_device,
                    [h for _, h, _ in items],
                    width,
                    prof,
                    cache=self.devcache,
                    key=None if rec is None else (rec, width, len(items), "x"),
                )
                try:
                    for (k, h, shape), o in zip(items, offs):
                        dev[k] = _rows(full, o, o + int(h.shape[0]), shape)
                finally:
                    ttnn.deallocate(full)
        except BaseException:
            for t in dev.values():
                ttnn.deallocate(t)
            raise
        return dev

    def _restore_paged(self, st, kv, slot, start, end, ids, parts, nkv, recs, key, prof) -> bool:
        """DNIJ_RESTORE_PAGES: the slot caches from their pages (restore_pages.restore), the export from the gathered
        record's entry halves and keys (restore_pages.export_restored), the decoder layers' window skips and the history
        as ``_restore_writes``; the window work waits in self.pending (DNIJ_RESTORE_DEFER=1, the caller's). False, with
        nothing written, when the export pieces are not all there or a page record was evicted meanwhile: the caller
        then takes the old path."""
        from . import restore_pages

        rt = self.rt
        if restore_pages.xpages_enabled():
            if not self._restore_xpaged(st, kv, slot, start, end, recs, parts, nkv, key, prof):
                return False
            for i in rt.layer_ids:
                if i in rt.decoder_set:
                    st.window[i].skip(start, end)
            previous = st.history[:start] if start else ids[:0]
            st.load_tokens(torch.cat((previous, ids)).long())
            prof.mark("history")
            return True
        dev = self._bulk_export(st, parts, nkv, end, prof=prof, rec=key)
        xe, xk, nk = {}, {}, {}
        for k in list(dev):
            if k[0] == "xe":
                xe.setdefault(k[1], [None, None])[k[2]] = dev.pop(k)
            elif k[0] == "xk":
                xk[k[1]] = dev.pop(k)
            elif k[0] == "nk":
                nk[k[1]] = dev.pop(k)
        try:
            ok = set(xe) == set(rt.sources) and all(v is not None for pair in xe.values() for v in pair)
            ok = ok and all(t.is_allocated() for t in recs.values())
            if not ok:
                self.pages["fallback"] += 1
                return False
            restore_pages.restore(rt, st, start, end, recs)
            prof.mark("pages")
            self.xk_written += restore_pages.export_restored(rt, st, kv, slot, start, xe, xk, nk)
            prof.mark("export")
        finally:
            for t in [
                *(t for pr in xe.values() for t in pr if t is not None),
                *xk.values(),
                *nk.values(),
                *dev.values(),
            ]:
                if t.is_allocated():
                    ttnn.deallocate(t)
        for i in rt.layer_ids:
            if i in rt.decoder_set:
                st.window[i].skip(start, end)
        previous = st.history[:start] if start else ids[:0]
        st.load_tokens(torch.cat((previous, ids)).long())
        prof.mark("history")
        return True

    def _restore_xpaged(self, st, kv, slot, start, end, recs, parts, nkv, key, prof) -> bool:
        """DNIJ_RESTORE_XPAGES: the slot caches from their pages and the export rows from the gathered record, both by
        page copy (restore_pages.restore + export_paged). False, with nothing written, when a piece is missing."""
        from . import restore_pages

        rt = self.rt
        g = self._gather_export(st, parts, nkv, end, prof=prof, rec=key)
        try:
            ents = g[512][1] if 512 in g else {}
            keys = g[128][1] if 128 in g else {}
            ok = set(g) == {512, 128} and all(("xe", i, c) in ents for i in rt.sources for c in (0, 1))
            ok = ok and all(("xk", i) in keys or ("nk", i) in keys for i in rt.sources)
            ok = ok and all(t.is_allocated() for t in recs.values())
            if not ok:
                self.pages["fallback"] += 1
                return False
            restore_pages.restore(rt, st, start, end, recs)
            prof.mark("pages")
            _, nxk = restore_pages.export_paged(rt, st, kv, slot, start, g[512][0], ents, g[128][0], keys)
            self.xk_written += nxk
            self.pages["xpaged"] += 1
            prof.mark("export")
        finally:
            for full, _ in g.values():
                if full.is_allocated():
                    ttnn.deallocate(full)
        return True

    def _restore_writes(
        self, rt, st, kv, slot, start, end, ids, parts, nkv, dev, xe=None, defer=False, prof=None, xk=None
    ):
        from .runtime import _Chunk

        try:
            rt._ctx = ctx = _Chunk(slot, start, end, kv.export)
            if xe:
                ctx.host_ent = xe  # lean restore 3: _on_write takes each source's entries from these (and pops them)
                if xk:
                    ctx.host_key = xk  # ENV_XK: and the keys of the sources listed, in the export's chip order
            try:
                k = 0
                for i in rt.sources:
                    for cache in (st.compress[i].ckv, st.compress[i].index_k):
                        up = dev.pop(k) if dev is not None else self._upload_one(parts[k])
                        k += 1
                        try:
                            cache.write(up, start, end)
                        finally:
                            ttnn.deallocate(up)
                rt._check_entries(ctx)
                if prof is not None:
                    prof.mark("writes")
            finally:
                rt._ctx = None
                for t in ctx.pending.values():
                    if t.is_allocated():
                        ttnn.deallocate(t)
            k = nkv
            for i in rt.layer_ids:
                c = st.window[i]
                if i in rt.decoder_set:
                    c.skip(start, end)
                elif defer:
                    k += 1  # (its ring load waits in self.pending)
                else:
                    c.truncate(None)
                    if dev is not None:
                        c.load_host(parts[k], end - 192, up=dev.pop(k))
                    else:
                        c.load_host(parts[k], end - 192)
                    k += 1
        finally:
            for t in (dev or {}).values():  # (an error part way: the pieces not handed over yet)
                ttnn.deallocate(t)
        if prof is not None:
            prof.mark("rings")
        # Contiguous hits start at zero. Each hit replaces its range of history before deriving the engram tails.
        previous = st.history[:start] if start else ids[:0]
        st.load_tokens(torch.cat((previous, ids)).long())
        if prof is not None:
            prof.mark("history")
