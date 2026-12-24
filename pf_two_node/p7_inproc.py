"""P-in-rel7 (p7demo): P's prefill driven IN-PROCESS, its zero-conversion state handed to a ``send`` callback (no socket, no fake D).

The pieces are the serve loop's (pf_two_node/test_p_queue_v2.py): the adapter runtime + engine caches (test_p_export2.build), the chunk plan
(p_plan.chunks_to), the server payload, the slab reads (export.TtnnReader) and the ZC exporter (zc_emit.ZcExporter). Differences:
  * synchronous export (each chunk: prefill_chunk, sync, read the KV-source layers' new rows, exporter ack): simple and exact; the serve loop's
    queued reads (P_ACK=nosync) are a later optimisation;
  * any DECODER_SKIP (the serve loop asserts exact): P-in-rel7 runs DECODER_SKIP=decode (layers 0-19 + layer 20's KV head; 21-39 never) and the
    hand-off is at cap; D replays [cap, n) on all 40 layers;
  * one request at a time, cold (no P-side prefix store: D's APC owns the hits).
``send`` takes whole frames (two_node_state frame format): the D side's tt/p7_handoff.LocalSink in the same process, or a file writer
(``FrameFile``: the FAKE_D_SAVE layout, req_<rid>.frames + ids_<rid>.npy, that the demo's precs arms load).
"""
import dataclasses
import os
import time

import numpy as np
import torch

LBC = {0: list(range(40)), 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
HIST_LAYERS = (2, 8, 14, 20)


def _store_paged():
    return os.environ.get("DS41_STORE", "slab") == "paged"


def _ids_caller():
    """pone H1-1: PONE_IDS_CALLER (default: on under DS41_STORE=paged, off otherwise)."""
    v = os.environ.get("PONE_IDS_CALLER")
    return _store_paged() if v is None else v == "1"


def _free_carry(ttnn, wc, t):
    """Free a TtWindowCache.carry() result unless it is (or aliases) the cache's own: the shared zero carry, or a full-range slice of the kept tail
    (a view of its buffer, K-1)."""
    if t is None or not t.is_allocated():
        return
    own = [getattr(getattr(wc, "tables", None), "zero_carry", None)]
    tail = getattr(wc, "_tail", None)
    if tail is not None:
        own.append(tail[1])
    if any(x is not None and x.is_allocated() and x.buffer_address() == t.buffer_address() for x in own):
        return
    ttnn.deallocate(t)


class FrameFile:
    """send callback writing the FAKE_D_SAVE layout of one request"""

    def __init__(self, outdir, rid, ids):
        os.makedirs(outdir, exist_ok=True)
        np.save(os.path.join(outdir, f"ids_{rid}.npy"), np.asarray(ids, dtype=np.uint32))
        self.f = open(os.path.join(outdir, f"req_{rid}.frames"), "wb")
        self.bytes = 0

    def __call__(self, fr):
        self.f.write(fr)
        self.bytes += len(fr)

    def close(self):
        self.f.close()


def _final_sizes(environ):
    """DSV41_RFP2_FINAL_SIZES (tt/pone_driver.final_sizes; read here without importing the driver)"""
    return [int(x) for x in environ.get("DSV41_RFP2_FINAL_SIZES", "").split(",") if x.strip()]


def size_build_order(sizes, environ):
    """the order P builds its sizes in: PONE_P_SIZES' (multi_size_sizes: largest first), with the DSV41_RFP2_FINAL_SIZES sizes moved last, so
    the main size and the 1024 lane are built exactly as without the flag (their buffers and L1_SMALL slabs where they were) and a size that
    does not fit fails at its own build"""
    added = set(_final_sizes(environ))
    return [c for c in sizes if c not in added] + [c for c in sizes if c in added]


class PInProc:
    def __init__(self, mesh_device, nslot=2, max_seq=1044480, log=print, n_layers=None):
        import ttnn
        from models.demos.common.bringup.testing.harness import spec

        from pf_two_node.export import TtnnReader

        self.ttnn, self.md, self.log = ttnn, mesh_device, log
        S = spec()
        S.data["target"]["seq"] = int(
            max_seq
        )  # (as the serve loop: the engine caches / settings read the target sequence)
        self.chunk = int(S.get("target.chunk"))
        self.sp = int(tuple(mesh_device.shape)[0])
        t0 = time.perf_counter()
        # layers built: DECODER_SKIP=decode never runs layers 21-39 (layer 20 = its KV head only), so P-in-rel7 holds layers 0-20 (P7_P_LAYERS, default
        # 21 under decode, else the spec's 40). (test_p_export2.build loads the spec's 40: weights + a 4x8 expert cache of 19 layers never used.)
        self.n_layers = int(
            n_layers
            or os.environ.get("P7_P_LAYERS")
            or (21 if os.environ.get("DS41_DECODER_SKIP") == "decode" else S.num_layers)
        )
        self.runtime, self.kv = self._build(mesh_device, nslot, max_seq, self.n_layers)
        self.model = self.runtime.model
        # pone M1 (PONE_P_SIZES, e.g. "5120,1024"; default one size): every other size a runtime lane (DS41PrefillRuntime.add_size:
        # the sibling model sharing every weight) with its own KV slots and warm-up, all before rel7's first capture. A request runs
        # one size end to end: ``with P.as_size(S): ...`` (prefill_store / store_steps take ``size=``).
        self.main_chunk, self.kvs = self.chunk, {self.chunk: self.kv}
        self._add_sizes(nslot, max_seq)
        self.trs = [TtnnReader(self.kv, s) for s in range(nslot)]
        # pone H1-1 (PONE_IDS_CALLER=1; default on under DS41_STORE=paged, =0 forces it off): the chunk's ids come from the
        # request (pf_two_node/ids_from_request.py), not the adapter's blocking read-back of the payload (audit-p H1 [M]:
        # with no per-chunk export / sync, 83.0 -> 73.1 ms a chunk)
        self.ids_ctx = None
        if _ids_caller():
            from pf_two_node import ids_from_request

            self.ids_ctx = ids_from_request.install(self.runtime)
        self.build_s = time.perf_counter() - t0
        log(
            f"P7 P in-process: built in {self.build_s:.1f} s, skip_mode {self.model.skip_mode}, chunk {self.chunk}, {nslot} slots x {max_seq}"
        )

    def _build(self, mesh_device, nslot, max_seq, n_layers):
        """= pf_two_node/test_p_export2.build with the layer count as a parameter"""
        from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C

        sp, tp = tuple(mesh_device.shape)
        adapter = get_adapter(C.adapter_name())
        hf = adapter.load_hf_config()
        hf.max_seq_len = max_seq
        params = PrefillRunParams(
            mesh_shape=(sp, tp),
            num_layers=int(n_layers),
            first_layer_idx=0,
            is_first_rank=True,
            is_last_rank=True,
            max_seq_len=max_seq,
            chunk_size=self.chunk,
            num_users=nslot,
            capacity_factor=8,
            num_links=2,
            gate_mode_name=adapter.default_gate_mode,
            kv_only_last_layer=True,
            weight_cache_path=adapter.weight_cache_path((sp, tp)),
        )
        from pf_two_node import p7_memprobe as MP

        st = {"before": MP.dram(mesh_device)}  # (P7: DRAM per bank at each build stage [M])
        self._adapter, self._params, self._hf = adapter, params, hf  # (pone M1: the other sizes' KV slots, _add_sizes)
        runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf, params=params)
        st["after_runtime_weights"] = MP.dram(mesh_device)
        kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
        st["after_kv_slots"] = MP.dram(mesh_device)
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        with store_api.paused():  # (pone ST-1: the warm-up chunks are no request; nothing goes to a store)
            runtime.compile(kv)
        st["after_compile"] = MP.dram(mesh_device)
        self.mem_stages = st
        self.log(f"P7 P memory stages {MP.dumps(st)}")
        if os.environ.get("P7_MEMPROBE") == "1":
            self.mem_breakdown = MP.breakdown({"runtime": runtime, "kv": kv})
            self.log(f"P7 P memory breakdown {MP.dumps(self.mem_breakdown)}")
        return runtime, kv

    def _chunks_async(self, ids, chunks, cap, rid, slot, tr, ex):
        """P7_P_ASYNC=1 (the serve loop's nosync export, pf_two_node/test_p_queue_v2.py): per chunk the KV-source rows' device slices are enqueued behind the
        chunk on CQ0, an event orders the deferred device->host copies on CQ ``P7_P_READ_CQ`` (default 1; the mesh needs 2 command queues), and a worker
        thread waits for that event, turns the copies into record bytes and feeds the exporter while the next chunk computes. Slices are released on this
        (the mesh) thread. -> seconds spent on this thread waiting for the worker at the end."""
        import queue
        import threading

        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

        from pf_two_node.export import chunk_export_events

        ttnn = self.ttnn
        read_cq = int(os.environ.get("P7_P_READ_CQ", "1"))
        jobs, done, err = queue.Queue(), queue.Queue(), []

        def worker():
            while True:
                it = jobs.get()
                if it is None:
                    return
                evs, items = it
                try:
                    ttnn.event_synchronize(evs[1])
                    for L, lo_, ce_, h in items:
                        ex.on_layer_ack(L, lo_, ce_, tr.finalize(h, self.chunk, free=False))
                except Exception as e:  # noqa: BLE001 - re-raised on the mesh thread
                    err.append(e)
                done.put(items)

        def drain():
            while True:
                try:
                    items = done.get_nowait()
                except queue.Empty:
                    return
                for *_x, h in items:
                    tr.release(h)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            for lo, hi, last in chunks:
                drain()
                inp = C.payload_tensor(
                    self.md, R.server_payload(ids[lo : lo + self.chunk], lo, hi, chunk=self.chunk, sp=self.sp)
                )
                self.runtime.prefill_chunk(
                    inp,
                    self.kv,
                    slot_id=slot,
                    actual_start=lo,
                    actual_end=hi,
                    request_id=rid,
                    last=last,
                    global_write_start=lo,
                    req_ids=ids,
                )
                ttnn.deallocate(inp)
                ce = min(-(-hi // 32) * 32, cap)
                items = [
                    (L, lo, ce, tr.start_layer(L, lo, ce, LBC, self.chunk, False, defer_read=True))
                    for L in HIST_LAYERS
                    if ce > lo
                ]
                evs = chunk_export_events(ttnn, self.md, tr, [h for *_x, h in items], read_cq)
                jobs.put((evs, items))
        finally:
            jobs.put(None)
            tw = time.perf_counter()
            th.join()
            drain()
        if err:
            raise err[0]
        return time.perf_counter() - tw

    def _add_sizes(self, nslot, max_seq):
        from models.demos.deepseek_v41_flash_d_p.tt import store_api
        from models.demos.deepseek_v41_flash_d_p.tt.model import multi_size_sizes

        from pf_two_node import p7_memprobe as MP

        added = set(_final_sizes(os.environ))
        probe = os.environ.get("P7_MEMPROBE") == "1"
        base = set()
        if (
            probe
        ):  # (the main size's buffers and the module caches before any sibling: what a size adds is measured against them)
            MP.breakdown(self._size_roots(), collect=base)
        l1 = {"before_sizes": MP.l1_small(self.md)}
        for c in size_build_order(multi_size_sizes(self.chunk), os.environ):
            if c == self.chunk:
                continue
            if c in added:
                self._check_l1_small(c, l1)
            m0 = MP.dram(self.md)
            l1_0 = MP.l1_small(self.md)
            try:
                self.runtime.add_size(c)
                params = dataclasses.replace(self._params, chunk_size=int(c))
                kv = self._adapter.allocate_kv_cache(mesh_device=self.md, hf_config=self._hf, params=params)
                with store_api.paused():
                    self.runtime.compile(kv, chunk_size=c)
            except Exception as e:
                if c not in added:
                    raise
                raise RuntimeError(
                    f"DSV41_RFP2_FINAL_SIZES: building P's {c} size failed ({type(e).__name__}: {e}); DRAM before it "
                    f"{MP.dumps(dict(before=m0))}. Its MoE block needs one more L1_SMALL words slab (2304 B a core) and ~70-80 MiB/bank "
                    "DRAM: boot without the flag, or with the mesh's l1_small_size raised"
                ) from e
            self.kvs[c] = kv
            self.mem_stages[f"size_{c}"] = MP.dram(self.md)
            l1_1 = MP.l1_small(self.md)
            if l1_0 is not None and l1_1 is not None:
                l1[c] = dict(after=l1_1, delta=l1_1["alloc"] - l1_0["alloc"])
                if added:
                    self.log(f"P7 P size {c}: L1_SMALL a bank {l1[c]}")
            if (
                probe
            ):  # (P7_MEMPROBE: the tensors this size added, by kind and name [C]; the allocator delta above is [M])
                bd = MP.breakdown(self._size_roots(), exclude=set(base), collect=base)
                self.log(f"P7 P size {c} breakdown {MP.dumps(bd)}")
            self.log(
                f"P7 P size {c}: lane + KV slots + warm-up, DRAM {MP.dumps(dict(before=m0, after=self.mem_stages[f'size_{c}']))}"
            )

    def _check_l1_small(self, c, l1):
        """DSV41_RFP2_FINAL_SIZES: before the added size ``c`` allocates anything, its L1_SMALL need against the mesh's free L1_SMALL (the
        need from the lane's measured build, l1 = {size: dict(after, delta)}); raises with the numbers instead of an OOM deep in a layer.
        No lane measured or no view: logged, not checked."""
        from pf_two_node import p7_memprobe as MP

        cur = MP.l1_small(self.md)
        lanes = [k for k in l1 if isinstance(k, int) and k not in set(_final_sizes(os.environ))]
        if cur is None or not lanes:
            self.log(f"P7 P size {c}: L1_SMALL not checked (view {cur}, measured sizes {lanes})")
            return
        lane = min(lanes)
        try:
            from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

            slabs = MBA.words_slabs(self.md)
            lane_slab = slabs.get(lane, (0, 2304))[1]
            size_slab = MBA.added_size_words_slab(c, mesh=self.md) or 2304
        except Exception as e:  # noqa: BLE001
            slabs, lane_slab, size_slab = {"unreadable": type(e).__name__}, 2304, 2304
        reserve = int(os.environ.get("DSV41_RFP2_L1_SMALL_RESERVE", "") or 512)
        need = MP.l1_small_need(l1[lane]["delta"], lane_slab, size_slab, reserve)
        msg = (
            f"P7 P size {c}: L1_SMALL a bank before its build: free {cur['free']} B (allocated {cur['alloc']}); the lane {lane} took "
            f"{l1[lane]['delta']} B (its words slab {lane_slab} B); size {c} needs ~{l1[lane]['delta'] - lane_slab + size_slab} B (words slab "
            f"{size_slab} B) + {reserve} B for the serving warm (DSV41_RFP2_L1_SMALL_RESERVE) = {need} B; slabs {slabs}"
        )
        self.log(msg)
        if cur["free"] < need:
            raise RuntimeError(
                f"DSV41_RFP2_FINAL_SIZES: {msg}: short by {need - cur['free']} B. Boot without the flag, trim the size's words slab "
                "(DSV41_RFP2_SIZE_WORDS_SLAB), or open the mesh with more L1_SMALL"
            )

    def _size_roots(self):
        """P7_MEMPROBE: the objects a P size's DRAM tensors hang off: the runtime (its lanes included), every size's KV caches and the
        d_p modules' load-time caches keyed by shape (they hold one buffer set a chunk size)"""
        import importlib

        roots = {"runtime": self.runtime, "kvs": self.kvs}
        for mod, names in (
            ("ccl", ("_SITES", "_PINS")),
            ("host_alloc", ("_TAIL_OUT", "_FORKS")),
            ("index_keys", ("_BUFFERS",)),
            ("history_gather", ("_BUF", "_AXES")),
            ("q_a", ("_TWINS",)),
            ("moe_block_v2_adapter", ("_BLOCKS", "_INPUTS", "_FEED", "_TAIL")),
            ("cand_bias", ("_SHARED",)),
            ("attention", ("_ZERO_HEADS",)),
        ):
            try:
                m = importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{mod}")
            except Exception:  # noqa: BLE001
                continue
            for n in names:
                if hasattr(m, n):
                    roots[f"{mod}.{n}"] = getattr(m, n)
        return roots

    def as_size(self, size):
        """pone M1: the body runs P at chunk size ``size`` (None / the main size: as before): P's chunk, KV slots and model, and the
        runtime's lane members (DS41PrefillRuntime.as_size)."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            if size is None or int(size) == self.chunk:
                yield self
                return
            c = int(size)
            if c not in self.kvs:
                raise ValueError(f"P chunk size {c}: not built (sizes {sorted(self.kvs)}; PONE_P_SIZES at the build)")
            saved = (self.chunk, self.kv, self.model)
            with self.runtime.as_size(c):
                self.chunk, self.kv, self.model = c, self.kvs[c], self.runtime.model
                try:
                    yield self
                finally:
                    self.chunk, self.kv, self.model = saved

        return ctx()

    def plan(self, cap):
        """chunks [(lo, hi, last)] covering [0, cap). Every boundary must be a multiple of KV_BLOCK_SIZE (64): with PREFILL_END=cap the runtime computes a
        chunk only up to its end // 64 x 64, so a boundary at 32 mod 64 leaves [b - 32, b) uncomputed (found on device: DECODER_SKIP=decode's last_start is
        cap - 32; without tailfit the chunk before it stopped at cap - 64). tailfit puts the boundaries on the chunk grid (5120); a 512-aligned cap's tail
        always fits one chunk."""
        from pf_two_node import p_plan as PL

        cap = int(cap)
        if (
            getattr(self.model, "skip_mode", None) == "decode"
        ):  # (the runtime marks every chunk not-last: no last-chunk start rule, plain grid chunks)
            chunks = [(lo, min(lo + self.chunk, cap), lo + self.chunk >= cap) for lo in range(0, cap, self.chunk)]
        else:
            chunks = PL.chunks_to(
                cap, 0, self.chunk, lambda e, *a: max(0, self.model.last_start(e, *a) // 64 * 64), tailfit=True
            )
        bad = [(lo, hi) for lo, hi, _ in chunks if lo % 64 or (hi % 64 and hi != cap)]
        if (
            bad
            or chunks[0][0] != 0
            or chunks[-1][1] != cap
            or any(chunks[i][1] != chunks[i + 1][0] for i in range(len(chunks) - 1))
        ):
            raise ValueError(f"P plan for cap {cap} is not a gap-free 64-aligned cover: {chunks}")
        return chunks

    def prefill(self, rid, ids, cap, send, geom, slot=0, dev=None):
        """compute [0, cap) of ``ids`` (cap a multiple of 512, < len(ids) + 1) and emit its ZC state (pages, key columns, halos, rings at cap)
        through ``send``. -> timing dict (compute_s: the chunks incl. the per-chunk reads; window_s; total_s)"""
        g = self.prefill_steps(rid, ids, cap, send, geom, slot=slot, dev=dev)
        while True:
            try:
                next(g)
            except StopIteration as e:
                return e.value

    # ---- pone ST-1: the store path (DS41_STORE=paged) ------------------------------------------------------------------------------------------------
    def prefill_store(self, rid, ids, cap, store, user, slot=0, carry=None, size=None):
        """``store_steps`` run to the end -> its timing dict. ``size`` (pone M1): the request's chunk size (None: the main one)"""
        with self.as_size(size):
            g = self.store_steps(rid, ids, cap, store, user, slot=slot, carry=carry)
            while True:
                try:
                    next(g)
                except StopIteration as e:
                    return e.value

    # ---- the resume hooks the backend forwards (apc's resume contract rows 4 / 5 / 8; state/pone_apc_resume_contract.md)
    def seed_history(self, slot, tokens, h, image_spans=None, sentinel=None):
        """Row 8: P's slot id history [0, h) from the request's tokens (Engram tails of the chunk at h; d_p tt/resume.seed_history)."""
        from models.demos.deepseek_v41_flash_d_p.tt import resume

        return resume.seed_history(self.runtime.state(self.kv, slot), tokens, int(h), image_spans, sentinel)

    def put_carry(self, store, layer, rows, end):
        """Row 4: a layer's window rows [end - 128, end) ([1, 1, 128, 512] bf16 ROW_MAJOR, natural order) -> the bound user's rings."""
        return store.put_carry(int(layer), rows, int(end), order="natural")

    def carry_restored(self, store, slot, part, h, layers, rows=None):
        """Rows 4-5 (ST-3): after the rings hold [h - 128, h) (the APC's halo restore of ``part``, or put_carry at a user switch),
        P's window caches of ``layers`` load that carry from the rings on the device (store.ring_loader), with load_host's
        bookkeeping, so the chunk at h reads it. Part B (20-39): the tail's (its zone windows); loaded here when listed.
        """
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        st = self.runtime.state(self.kv, slot)
        return store_api.load_window_carry(
            st.window, layers, int(h), store, rows=rows
        )  # (rows: the APC's bf16 halos: exact)

    def warm_store(self, store, user, n_chunks=2):
        """pone D6: one store-path request of junk ids on a FREE ``user`` (n_chunks whole chunks + a partial one), before
        rel7's first capture: every program and every lazily made buffer of the store path (P's chunk kinds: cold, continued,
        partial last; the store's writes and carries) exists before the capture. Builds nothing on a later request of
        the same chunk size. The user's pages are released afterwards."""
        cap = int(n_chunks) * self.chunk + self.chunk // 2
        ids = np.full(cap + 64, 100, dtype=np.int64)
        # (two requests: a KV-block-aligned end (the final carry from the snapshot) and an unaligned one (the exact select,
        # audit_wire F-W1): both final-carry program sets exist before the capture)
        for c in (cap, cap + 37):
            tm = self.prefill_store(-1, ids, c, store, user)
            store.pool.release(int(user))
            store.pool.sync_page_table()
        return tm

    def store_steps(self, rid, ids, cap, store, user, slot=0, carry=None):
        """pone ST-1 (relpf/pone/PLAN.md): compute [0, cap) of ``ids`` for rel7's global user ``user`` with the chunk rows going to ``store`` (rel7's
        tt/p_store.PagedPStore, installed for the request: tt/store_api.publish from P's compressor) on the device. Per chunk: the store's id tables (h2d),
        the chunk; no slices, no read-back, no sync, no frames (the ZC / export path is not used). ``carry`` (default PONE_STORE_CARRY, on): after the last
        chunk the window rows at cap of the layers P computed (0-19 under DECODER_SKIP=decode) -> store.put_carry (rel7's rings). One sync
        after the chunks and one after the carries (PONE_STORE_NOSYNC=1: none; compute_s is then host enqueue time). Yields (lo, hi) after each chunk is enqueued; returns the timing dict.
        P still reads its own slot state (ST-1): a request starts at 0 (a resume at an APC hit is Ph2)."""
        ttnn = self.ttnn
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        assert store_api.mode() == "paged", "store_steps needs DS41_STORE=paged (P's compressor publishes to the store)"
        cap = int(cap)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        assert 0 < cap <= ids.size, (cap, ids.size)
        carry = os.environ.get("PONE_STORE_CARRY", "1") == "1" if carry is None else bool(carry)
        chunks = self.plan(cap)
        req_ids = ids if self.ids_ctx is not None else None
        ctimes = [] if os.environ.get("P7_P_CHUNK_TIMES", "0") == "1" else None
        nosync = os.environ.get("PONE_STORE_NOSYNC", "0") == "1"
        prev = store_api.install(store)
        t0 = time.perf_counter()
        try:
            store.bind(user, None, 0, cap, False)
            if ctimes is not None:
                ttnn.synchronize_device(self.md)
            tc = time.perf_counter()
            guard = getattr(store, "trace_guard", None) if os.environ.get("DS41_P_TRACE_GUARD", "0") == "1" else None
            host_s = (
                0.0  # (host time inside the chunk loop: store tables + the chunk's enqueue; is the driver host-bound?)
            )
            for lo, hi, last in chunks:
                th = time.perf_counter()
                if guard is not None:  # (pone D7: rel7's tracked ids before the chunk; checked after it)
                    guard.begin()
                store.chunk(lo, hi, self.chunk)
                inp = C.payload_tensor(
                    self.md, R.server_payload(ids[lo : lo + self.chunk], lo, hi, chunk=self.chunk, sp=self.sp)
                )
                self.runtime.prefill_chunk(
                    inp,
                    self.kv,
                    slot_id=slot,
                    actual_start=lo,
                    actual_end=hi,
                    request_id=rid,
                    last=last,
                    global_write_start=lo,
                    req_ids=req_ids,
                )
                ttnn.deallocate(inp)
                host_s += time.perf_counter() - th
                if (
                    guard is not None
                ):  # (TRACE_SAFE's end_chunk ran in the runtime: nothing of the chunk may stay tracked)
                    guard.check(f"rid {rid} chunk [{lo}, {hi})")
                if ctimes is not None:  # (P7_P_CHUNK_TIMES=1: the chunk's device time alone)
                    ttnn.synchronize_device(self.md)
                    ctimes.append(round(1e3 * (time.perf_counter() - tc), 2))
                yield (lo, hi)
                tc = time.perf_counter()
            if not nosync:  # (one sync a request: compute_s comparable with prefill_steps' (its sync after the chunks))
                ttnn.synchronize_device(self.md)
            t1 = time.perf_counter()
            nwin = 0
            if carry:
                nwin = min(self.n_layers, 20) if os.environ.get("DS41_DECODER_SKIP") == "decode" else self.n_layers
                st = self.runtime.state(self.kv, slot)
                # (PONE_STORE_CARRY_SRC; the store's default auto = the snapshot when it serves cap, else the exact select:
                # any cap, fixed shapes (audit_wire F-W1, F-S10))
                src = store_api.carry_source()
                if store_api.carry_batch_on() and getattr(store, "carry_all", None) is not None:
                    # (PONE_STORE_CARRY_BATCH=1: every layer's rows into the store's carry_all, one put_carries)
                    store_api.final_carries(
                        st.window, range(nwin), cap, store, src, free=lambda wc, t: _free_carry(ttnn, wc, t)
                    )
                else:
                    for L in range(nwin):
                        wc = st.window[L]
                        rows, order, owned = store_api.final_carry(wc, cap, store, src)
                        store.put_carry(L, rows, cap, order=order)
                        if owned:
                            _free_carry(ttnn, wc, rows)
            sstats = store.finish()
        except BaseException:
            if store.binding is not None:
                store.finish()
            raise
        finally:
            store_api.install(prev)
        if not nosync:
            ttnn.synchronize_device(self.md)
        t2 = time.perf_counter()
        tm = dict(
            chunks=len(chunks),
            compute_s=round(t1 - t0, 4),
            read_s=0.0,
            window_s=round(t2 - t1, 4),
            carries=nwin,
            store=sstats,
        )
        tm["host_ms_per_chunk"] = round(1e3 * host_s / max(1, len(chunks)), 2)
        if ctimes:
            tm["chunk_ms"] = ctimes
        tm["total_s"] = round(time.perf_counter() - t0, 4)
        return tm

    def prefill_steps(self, rid, ids, cap, send, geom, slot=0, dev=None):
        """``prefill`` as a generator (p7serve, DSV41_P7_STEP_CHUNKS > 0): yields (lo, hi) after each synchronous chunk (its reads done, the device
        idle for P), so the caller can run other device work (D's decode / prefill steps) between P's chunks; returns the timing dict (StopIteration.value).
        P7_P_ASYNC=1 runs every chunk before the first yield (no step points). P's slot state lives in its own persistent KV cache, untouched by D.
        """
        ttnn = self.ttnn
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

        from pf_two_node import frames as F
        from pf_two_node.zc_emit import ZcExporter

        cap = int(cap)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        t1p0 = (
            getattr(dev, "t1_p0", None) if dev is not None else None
        )  # (P1D T1: P computes the whole prompt; layer 20 in full on chunks past t1_p0)
        assert (cap % 512 == 0 or t1p0 is not None) and 0 < cap <= ids.size, (cap, ids.size)
        chunks = self.plan(cap)
        tr = self.trs[slot]
        t0 = time.perf_counter()
        # dev (P1D S1, pf_two_node/p7_devhandoff.DevPages): the chunk rows go to D's pages on the device; only keys / halos / rings travel as records
        begin = {
            "request_id": rid,
            "n": cap,
            "cap": cap,
            "ship_from": 0,
            "zc": 1,
            "zc_end": "cap",
            "zc_s3": 0,
            **({"dev_pages": 1} if dev is not None else {}),
            **({"dev_windows": 1} if dev is not None and dev.windows_on else {}),
            **({"dev_keys": 1} if dev is not None and dev.keys_on else {}),
        }
        send(F.pack_json(F.T_REQ_BEGIN, begin, rid))
        ex = ZcExporter(
            rid, cap, 0, send, geom=geom, dev_pages=dev is not None, dev_windows=dev is not None and dev.windows_on
        )
        lbc = (
            LBC if dev is None else {k: v for k, v in LBC.items() if k in (2, 4)}
        )  # (dev: read back the key configs only)
        t_read = 0.0
        if os.environ.get("P7_P_ASYNC", "0") == "1":
            assert dev is None, "P7_DEVPAGES with P7_P_ASYNC: not supported"
            t_read = self._chunks_async(ids, chunks, cap, rid, slot, tr, ex)
            chunks_done = True
        else:
            chunks_done = False
        noexp = os.environ.get("P7_P_NOEXPORT", "0") == "1"
        ctimes = [] if os.environ.get("P7_P_CHUNK_TIMES", "0") == "1" else None
        if ctimes is not None:
            ttnn.synchronize_device(self.md)
        tc = time.perf_counter()
        host_s = 0.0
        for lo, hi, last in [] if chunks_done else chunks:
            th = time.perf_counter()
            inp = C.payload_tensor(
                self.md, R.server_payload(ids[lo : lo + self.chunk], lo, hi, chunk=self.chunk, sp=self.sp)
            )
            zone = t1p0 is not None and hi > t1p0
            if zone:
                self.runtime.t1_last, self.runtime.keep_last_out = True, True
            self.runtime.prefill_chunk(
                inp,
                self.kv,
                slot_id=slot,
                actual_start=lo,
                actual_end=hi,
                request_id=rid,
                last=True if zone else last,
                global_write_start=lo,
                req_ids=ids,
            )
            ttnn.deallocate(inp)
            host_s += time.perf_counter() - th
            if zone:
                self.runtime.t1_last, self.runtime.keep_last_out = False, False
                dev.t1_take(lo, hi, self.runtime.last_out)
                self.runtime.last_out = None
            if (
                ctimes is not None
            ):  # (P7_P_CHUNK_TIMES=1: the chunk's device time alone, synced before its export slices)
                ttnn.synchronize_device(self.md)
                ctimes.append(round(1e3 * (time.perf_counter() - tc), 2))
            tr0 = time.perf_counter()
            ce = min(-(-hi // 32) * 32, cap)
            if (
                noexp
            ):  # (P7_P_NOEXPORT=1, timing only: no KV-source slices / reads / exporter acks; the frames are incomplete)
                yield (lo, hi)
                tc = time.perf_counter()  # (after the yield: the caller's work between chunks is not P's chunk time)
                continue
            if dev is not None:
                dev.chunk_rows(lo, ce)
                if dev.keys_on:  # (P1D S1b: nothing to read back: pages and keys both go to D on the device)
                    yield (lo, hi)
                    tc = time.perf_counter()
                    continue
            hs = [(L, tr.start_layer(L, lo, ce, lbc, self.chunk, False)) for L in HIST_LAYERS if ce > lo]
            ttnn.synchronize_device(self.md)
            for L, h in hs:
                pre = tr.finalize(h, self.chunk, free=False)
                tr.release(h)
                ex.on_layer_ack(L, lo, ce, pre)
            t_read += time.perf_counter() - tr0
            yield (lo, hi)
            tc = time.perf_counter()
        ttnn.synchronize_device(self.md)
        t1 = time.perf_counter()
        st = self.runtime.state(self.kv, slot)
        # windows: layers 0-19 from P (layer 20 is a KV head only under decode, 21-39 not built): zeros for the rest, as D's assembler wants all 40
        nwin = min(self.n_layers, 20) if os.environ.get("DS41_DECODER_SKIP") == "decode" else self.n_layers
        if t1p0 is not None:  # (T1: layer 20 ran in full on the zone chunks: its window at cap is P's too)
            nwin = min(self.n_layers, 21)
        zero = torch.zeros(128, 512, dtype=torch.bfloat16)
        if dev is not None and dev.keys_on:  # (P1D S1b: D's key-slab rows of every owner layer, on the device)
            dev.build_keys()
        if (
            dev is not None and dev.windows_on
        ):  # (P1D S1c: halo rows [cap - 128, cap) of layers 0..nwin-1 on the device; D writes halos + rings)
            dev.take_windows({L: st.window[L].carry(cap) for L in range(nwin)}, getattr(st.window[0], "tables", None))
            rings = {}
        else:
            rings = {L: (st.window[L].ring_host(cap).to(torch.bfloat16) if L < nwin else zero) for L in range(40)}
        ex.window(rings)
        t2 = time.perf_counter()
        tm = dict(chunks=len(chunks), compute_s=round(t1 - t0, 4), read_s=round(t_read, 4), window_s=round(t2 - t1, 4))
        tm["host_ms_per_chunk"] = round(1e3 * host_s / max(1, len(chunks)), 2)
        if ctimes:
            tm["chunk_ms"] = ctimes
        send(F.pack_json(F.T_REQ_END, ex.end_payload(timing=tm), rid))
        tm["total_s"] = round(time.perf_counter() - t0, 4)
        return tm
