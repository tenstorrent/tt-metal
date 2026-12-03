"""P-side record export (TWO_NODE_INTERFACE.md section 4): reads the branch's served records through its address table (UMD, as the
KV-manager migration worker does) and turns each layer ack into REC + LAYER_ACK frames. No ttnn import at module level."""
import os
import time
import zlib

from . import frames as F

BLOB = os.environ.get("P_BLOB", "1") == "1"  # P_BLOB=0: the old list-of-32-token-records export path


class RecordReader:
    """Reads one 32-token record = one table entry (one DRAM bank, one UMD read) of one chip of its device group."""

    def __init__(self, table_path, dmap):
        import ttnn
        self.D = ttnn.experimental.disaggregation
        self.table = self.D.import_from_protobuf_file(table_path)
        self.dmap = dmap
        self.cid = {self.table.config_name(i): i for i in range(self.table.num_configs())}
        self.groups = {}
        self.reads = 0
        self.read_s = 0.0

    def _chips(self, loc):
        g = loc.device_group_index
        if g not in self.groups:
            ks = [(int(n.mesh_id), int(n.chip_id)) for n in self.table.get_device_group(g).fabric_node_ids]
            self.groups[g] = [self.dmap[k] for k in ks if k in self.dmap]
        return self.groups[g]

    def read_records(self, items, slot, pool=None):
        """items: [(cfg_id, layer, pos)] -> [bytes] in the same order. Records of one chip that are adjacent in one DRAM bank (ND-sharded
        ROUND_ROBIN_1D: shard j sits in bank j % B at offset (j // B) * record bytes) are merged into one UMD read; the merged reads of
        different chips/banks run on ``pool`` (a ThreadPoolExecutor) when given."""
        by = {}
        for i, (cfg, layer, pos) in enumerate(items):
            name = F.CFG[cfg][0]
            loc = self.table.lookup(layer, pos, slot, self.cid[name])
            if not loc.size_bytes:
                raise KeyError(f"no table entry cfg {name} slot {slot} layer {layer} pos {pos}")
            assert loc.size_bytes == F.CFG[cfg][3], (name, loc.size_bytes)
            by.setdefault(self._chips(loc)[0], []).append((loc.noc_addr, loc.size_bytes, i))
        tasks = []
        for uid, lst in by.items():
            lst.sort()
            cur = None
            for addr, size, i in lst:
                if cur is not None and cur[1] + cur[2] == addr:
                    cur[2] += size
                    cur[3].append((i, size))
                else:
                    cur = [uid, addr, size, [(i, size)]]
                    tasks.append(cur)
        out = [None] * len(items)

        def do(t):
            uid, addr, total, parts = t
            raw = bytes(self.D.read_dram_umd(uid, addr, total))
            o = 0
            for i, size in parts:
                out[i] = raw[o : o + size]
                o += size

        t0 = time.perf_counter()
        if pool is None:
            for t in tasks:
                do(t)
        else:
            list(pool.map(do, tasks))
        self.read_s += time.perf_counter() - t0
        self.reads += len(tasks)
        self.last_tasks = len(tasks)
        return out

    def record(self, cfg_id, slot, layer, pos, all_chips=False):
        """bytes of the record (first chip of the group; all_chips=True reads every chip and returns (bytes, n_mismatch))."""
        name = F.CFG[cfg_id][0]
        loc = self.table.lookup(layer, pos, slot, self.cid[name])
        if not loc.size_bytes:
            raise KeyError(f"no table entry cfg {name} slot {slot} layer {layer} pos {pos}")
        assert loc.size_bytes == F.CFG[cfg_id][3], (name, loc.size_bytes)
        chips = self._chips(loc)
        t0 = time.perf_counter()
        if not all_chips:
            raw = bytes(self.D.read_dram_umd(chips[0], loc.noc_addr, loc.size_bytes))
            self.reads += 1
            self.read_s += time.perf_counter() - t0
            return raw
        raws = [bytes(self.D.read_dram_umd(u, loc.noc_addr, loc.size_bytes)) for u in chips]
        self.reads += len(raws)
        self.read_s += time.perf_counter() - t0
        return raws[0], sum(r != raws[0] for r in raws[1:]), len(raws)


_FIN_POOL = [None, None]


def _fin_pool():
    """P_FINALIZE_THREADS=N (default 0 = serial): thread pool for the finalize of the chunk slabs of one handle (to_torch + torch copies release the GIL)."""
    n = int(os.environ.get("P_FINALIZE_THREADS", "0"))
    if n <= 1:
        return None
    if _FIN_POOL[0] is None or _FIN_POOL[1] != n:
        from concurrent.futures import ThreadPoolExecutor

        _FIN_POOL[0], _FIN_POOL[1] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="fin"), n
    return _FIN_POOL[0]


def slab_natural(allc, hs, dedup, tp, r0, r1, view_ok=True):
    """allc: the mesh composer output [chips, (1,) hs, width] (chip-linear order r * TP + c). -> natural-order rows [r0, r1) as a contiguous 2-D tensor.
    dedup (TP-striped): chip-linear order IS natural order (a view: no stack, no copy). replicated over TP: one column's copy of every SP row (strided view, one copy by reshape)."""
    n = allc.shape[0]  # chips (the composer concatenates the per-chip [.., hs, width] tensors on dim 0)
    w = allc.shape[-1]
    if view_ok and dedup and tp > 1:
        nat = allc.reshape(n * hs, w)
    else:
        shards = allc.reshape(n, hs, w)
        if not (dedup and tp > 1):
            shards = shards[::tp]
        nat = shards.reshape(shards.shape[0] * hs, w)
    nat = nat[r0:r1]
    return nat if nat.is_contiguous() else nat.contiguous()


class TtnnReader:
    """Reads one chunk's records of a (config, layer) through ttnn (device slice of the slab's local rows of the chunk, then one DMA read per chip) and
    returns them in natural token order, split into 32-token records. Same bytes as the UMD record reads (checked by the tests), ~DMA speed instead of
    PCIe-BAR UMD reads. Must run on the thread that owns the mesh (the one enqueuing the model)."""

    def __init__(self, kv, slot):
        self.c = kv.contract
        self.slabs = self.c.slabs(slot)
        self.cfg = {cd["name"]: cd for cd in self.c.configs}
        self.t_read = 0.0
        self.nbytes = 0
        self.prof = {"to_torch_s": 0.0, "convert_s": 0.0, "join_s": 0.0, "bytes": 0, "calls": 0}

    def read(self, cfg_id, layer, chunk_idx, n_tokens):
        import torch
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.served import dealloc

        name = F.CFG[cfg_id][0]
        cd = self.cfg[name]
        g = self.c.geo
        hs = cd["stripe"] // cd["ratio"]
        t0 = time.perf_counter()
        sl = self.slabs[layer][name].slice_rows(chunk_idx * hs, (chunk_idx + 1) * hs)
        if os.environ.get("P_COMPOSER", "1") == "1":  # one mesh-wide read: the per-chip DMAs run in parallel inside ttnn
            allc = ttnn.to_torch(sl, mesh_composer=ttnn.ConcatMeshToTensor(self.c.mesh, dim=0))
            shards = list(allc.reshape(allc.shape[0], hs, -1))
        else:
            shards = [ttnn.to_torch(t).reshape(hs, -1) for t in ttnn.get_device_tensors(sl)]
        dealloc(sl)
        if not (cd["dedup"] and g.tp > 1):
            shards = shards[:: g.tp]
        nat = torch.stack(shards, dim=0).reshape(len(shards) * hs, -1)[: n_tokens // cd["ratio"]].contiguous()
        raw = nat.view(torch.uint8).numpy().tobytes()
        rb = F.CFG[cfg_id][3]
        assert len(raw) == n_tokens // 32 * rb, (len(raw), n_tokens, rb)
        self.t_read += time.perf_counter() - t0
        self.nbytes += len(raw)
        return [raw[i : i + rb] for i in range(0, len(raw), rb)]

    def start_layer(self, layer, cs, ce, layers_by_cfg, chunk, snapshot, defer_read=False):
        """Enqueue (device slices + NON-blocking device->host copies) of this layer's new history rows [cs, ce) and, if ``snapshot``, its
        128-row window snapshot (chip 0). Returns a handle; ``finalize`` after the next ttnn.synchronize_device (the runtime syncs
        before every ack callback) turns it into record bytes. Cost on the calling thread: op dispatch only.
        ``defer_read`` (P_EXPORT_CQ): only the device slices are enqueued (on CQ0, behind the chunk); the D2H copies are issued later on another command
        queue by ``issue_reads`` after an event ordering them behind the slices."""
        import ttnn

        t0 = time.perf_counter()
        h = {"layer": layer, "cs": cs, "ce": ce, "hist": [], "snap": None}
        for cfg in (1, 2, 3, 4):
            if layer in layers_by_cfg.get(cfg, ()) and ce > cs:
                cd = self.cfg[F.CFG[cfg][0]]
                hs = cd["stripe"] // cd["ratio"]
                for c in range(cs // chunk, (ce - 1) // chunk + 1):
                    sl = self.slabs[layer][F.CFG[cfg][0]].slice_rows(c * hs, (c + 1) * hs)
                    h["hist"].append([cfg, c, sl, None if defer_read else ttnn.from_device(sl, blocking=False)])
        if snapshot:
            sl = self.slabs[layer][F.CFG[0][0]].slice_rows(0, 128)
            d0 = ttnn.get_device_tensors(sl)[0]
            h["snap"] = [sl, None if defer_read else ttnn.from_device(d0, blocking=False), d0]
        self.t_start = getattr(self, "t_start", 0.0) + time.perf_counter() - t0
        return h

    def issue_reads(self, h, cq):
        """Issue the deferred D2H copies of a handle on command queue ``cq`` (the caller made ``cq`` wait for the event after the slices)."""
        import ttnn

        for e in h["hist"]:
            if e[3] is None:
                e[3] = ttnn.from_device(e[2], blocking=False, queue_id=cq)
        if h["snap"] is not None and h["snap"][1] is None:
            h["snap"][1] = ttnn.from_device(h["snap"][2], blocking=False, queue_id=cq)

    def release(self, h):
        from models.demos.deepseek_v41_flash_d_p.tt.served import dealloc

        for _cfg, _c, sl, _host in h["hist"]:
            dealloc(sl)
        if h["snap"] is not None:
            dealloc(h["snap"][0])

    def finalize(self, h, chunk, free=True):
        import torch
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.served import dealloc

        t0 = time.perf_counter()
        g = self.c.geo
        pre = {}
        parts = {}
        pf = self.prof

        def one(item):
            cfg, c, sl, host = item
            cd = self.cfg[F.CFG[cfg][0]]
            hs = cd["stripe"] // cd["ratio"]
            ta = time.perf_counter()
            allc = ttnn.to_torch(host, mesh_composer=ttnn.ConcatMeshToTensor(self.c.mesh, dim=0))
            tb = time.perf_counter()
            if free:
                dealloc(sl)
            lo, hi = max(h["cs"], c * chunk), min(h["ce"], (c + 1) * chunk)
            rb = F.CFG[cfg][3]
            nat = slab_natural(allc, hs, cd["dedup"], g.tp, (lo - c * chunk) // cd["ratio"], (hi - c * chunk) // cd["ratio"], view_ok=BLOB)
            tc = time.perf_counter()
            arr = nat.view(torch.uint8).numpy()  # no copy: joined once per (cfg, handle) below
            assert arr.size == (hi - lo) // 32 * rb, (cfg, arr.size, lo, hi)
            pf["to_torch_s"] += tb - ta
            pf["convert_s"] += tc - tb
            pf["bytes"] += arr.size
            pf["calls"] += 1
            return cfg, arr, rb

        items = h["hist"]
        pool = _fin_pool()
        results = list(pool.map(one, items)) if (pool is not None and len(items) > 1) else [one(it) for it in items]  # P_FINALIZE_THREADS: to_torch (composer gather) and the slab conversion of different chunk slabs in parallel; order kept
        for cfg, arr, rb in results:
            if BLOB:
                parts.setdefault(cfg, []).append(arr)
            else:
                raw = arr.tobytes()
                pre.setdefault(cfg, []).extend(raw[i : i + rb] for i in range(0, len(raw), rb))
            self.nbytes += arr.size
        td = time.perf_counter()
        for cfg, lst in parts.items():  # ONE copy per (cfg, handle) (the old `pre[cfg] = pre[cfg] + raw` was quadratic in the number of chunk slabs: 5.4 s for 91 slabs of one cfg)
            pre[cfg] = lst[0].tobytes() if len(lst) == 1 else b"".join(lst)
        pf["join_s"] += time.perf_counter() - td
        if h["snap"] is not None:
            sl, host = h["snap"][0], h["snap"][1]
            t = ttnn.to_torch(host).reshape(128, 512).contiguous()
            if free:
                dealloc(sl)
            raw = t.view(torch.uint8).numpy().tobytes()
            pre[0] = raw if BLOB else [raw[i : i + 32768] for i in range(0, len(raw), 32768)]
            self.nbytes += len(raw)
        self.t_read += time.perf_counter() - t0
        return pre

    def read_layer(self, layer, cs, ce, layers_by_cfg, chunk):
        out = {}
        for cfg in (1, 2, 3, 4):
            if layer in layers_by_cfg.get(cfg, ()) and ce > cs:
                out[cfg] = self.read(cfg, layer, cs // chunk, ce - cs)
        return out


class Exporter:
    """Turns the branch's per-layer acks into frames. ``send(bytes)`` takes one complete frame (header + payload)."""

    def __init__(self, reader, slot, request_id, cap, layers_by_cfg, window_valid, send, crc=True, keep=False, pool=None):
        self.r, self.slot, self.rid, self.cap = reader, slot, request_id, cap
        self.layers_by_cfg = {c: list(ls) for c, ls in layers_by_cfg.items()}  # cfg -> layers (no aliases)
        self.window_valid = set(window_valid)
        self.send, self.crc, self.keep, self.pool = send, crc, keep, pool
        self.q = None
        self.worker = None
        self.err = None
        self.t_done = None
        self.seq = 0
        self.total_frames = self.total_bytes = 0
        self.hist_bytes = self.snap_bytes = 0
        self.digest = {}  # (cfg, layer) -> running crc32 over records in position order
        self.data = {}  # (cfg, layer) -> bytearray (keep=True, tests)
        self.layer_bytes = {}
        self.acks = []
        self.t_first = None
        self.read_s = 0.0
        self.send_s = 0.0

    def _emit(self, cfg, layer, pos0, recs):
        rb = F.CFG[cfg][3]
        per = (F.MAX_PAYLOAD - 24) // rb
        nf = nb = 0
        for a in range(0, len(recs), per):
            part = recs[a:a + per]
            body = b"".join(part)
            fr = F.pack_rec(cfg, layer, pos0 + a * 32, len(part), rb, self.seq, body, self.rid, self.crc)
            t0 = time.perf_counter()
            self.send(fr)
            self.send_s += time.perf_counter() - t0
            self.seq += 1
            nf += 1
            nb += len(body)
        self.digest[(cfg, layer)] = zlib.crc32(b"".join(recs), self.digest.get((cfg, layer), 0)) & 0xFFFFFFFF
        if self.keep:
            self.data.setdefault((cfg, layer), bytearray()).extend(b"".join(recs))
        return nf, nb

    def _emit_blob(self, cfg, layer, pos0, blob):
        rb = F.CFG[cfg][3]
        nrec = len(blob) // rb
        per = (F.MAX_PAYLOAD - 24) // rb
        mv = memoryview(blob)
        nf = nb = 0
        for a in range(0, nrec, per):
            k = min(per, nrec - a)
            part = mv[a * rb:(a + k) * rb]
            fr = F.pack_rec(cfg, layer, pos0 + a * 32, k, rb, self.seq, part, self.rid, self.crc)
            t0 = time.perf_counter()
            self.send(fr)
            self.send_s += time.perf_counter() - t0
            self.seq += 1
            nf += 1
            nb += len(part)
        self.digest[(cfg, layer)] = zlib.crc32(blob, self.digest.get((cfg, layer), 0)) & 0xFFFFFFFF
        if self.keep:
            self.data.setdefault((cfg, layer), bytearray()).extend(blob)
        return nf, nb

    def _on_layer_ack_blob(self, layer, cs, ce, pre):
        if self.t_first is None:
            self.t_first = time.perf_counter()
        nf = nb = 0
        for cfg in (1, 2, 3, 4, 0):
            blob = pre.get(cfg)
            if not blob:
                continue
            f, b = self._emit_blob(cfg, layer, cs if cfg else 0, blob)
            nf += f
            nb += b
            if cfg == 0:
                self.snap_bytes += b
            else:
                self.hist_bytes += b
            self.layer_bytes[layer] = self.layer_bytes.get(layer, 0) + b
        if nf:
            self.send(F.pack_layer_ack(layer, cs, min(ce, self.cap), nf, nb, self.rid, self.crc))
            self.total_frames += nf + 1
            self.total_bytes += nb
            self.acks.append((layer, cs, min(ce, self.cap), nf, nb))

    def on_layer_ack(self, layer, cs, ce, pre=None):
        if pre is not None and any(isinstance(v, (bytes, bytearray)) for v in pre.values()):
            return self._on_layer_ack_blob(layer, cs, ce, pre)
        """The branch's ack of ``layer`` for the chunk [cs, ce): its records are final. Exports the new history records and, on the
        last chunk (ce >= cap), the layer's snapshot; then the LAYER_ACK frame. Layers with no data send nothing."""
        if self.t_first is None:
            self.t_first = time.perf_counter()
        ce = min(ce, self.cap)
        last = ce >= self.cap
        nf = nb = 0
        t0 = time.perf_counter()
        items = []
        for cfg in (1, 2, 3, 4):
            if layer in self.layers_by_cfg.get(cfg, ()) and ce > cs:
                items += [(cfg, layer, p) for p in range(cs, ce, 32)]
        if last and layer in self.window_valid:
            items += [(0, layer, p) for p in range(0, 128, 32)]
        if pre is not None:  # everything already read through ttnn (TtnnReader.finalize): history cfgs 1-4 and the snapshot (cfg 0)
            raws = [r for cfg in (1, 2, 3, 4, 0) for r in pre.get(cfg, [])]
            assert len(raws) == len(items), (layer, cs, ce, len(raws), len(items))
        else:
            raws = self.r.read_records(items, self.slot, self.pool)
        todo = []
        for (cfg, lay, p), raw in zip(items, raws):
            if todo and todo[-1][0] == cfg:
                todo[-1][3].append(raw)
            else:
                todo.append((cfg, lay, p if cfg else 0, [raw]))
        self.read_s += time.perf_counter() - t0
        for cfg, lay, p0, recs in todo:
            f, b = self._emit(cfg, lay, p0, recs)
            nf += f
            nb += b
            if cfg == 0:
                self.snap_bytes += b
            else:
                self.hist_bytes += b
            self.layer_bytes[layer] = self.layer_bytes.get(layer, 0) + b
        if todo:
            self.send(F.pack_layer_ack(layer, cs, ce, nf, nb, self.rid, self.crc))
            self.total_frames += nf + 1
            self.total_bytes += nb
            self.acks.append((layer, cs, ce, nf, nb))
        self.total_frames += 0

    def end_payload(self, timing=None):
        return {"request_id": self.rid, "cap": self.cap, "total_frames": self.total_frames, "total_bytes": self.total_bytes,
                "digest": {f"{c}:{l}": f"{v:08x}" for (c, l), v in sorted(self.digest.items())}, "timing": timing or {}}

    # ---- asynchronous mode: the branch's ack callback only enqueues; a worker thread reads + sends behind the compute
    def start_async(self):
        import queue
        import threading

        self.q = queue.Queue()

        def run():
            try:
                while True:
                    it = self.q.get()
                    if it is None:
                        break
                    self.on_layer_ack(*it)
                self.t_done = time.perf_counter()
            except Exception as e:  # noqa
                self.err = e
                self.t_done = time.perf_counter()

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def enqueue_ack(self, layer, cs, ce, pre=None):
        self.q.put((layer, cs, ce, pre))

    def finish(self):
        if self.worker is not None:
            self.q.put(None)
            self.worker.join()
            if self.err:
                raise self.err


def chunk_export_events(ttnn, mesh, reader, handles, read_cq):
    """After a chunk's compute and its export slices were enqueued on CQ0: returns (ev_compute, ev_reads).
    read_cq None: the reads were issued with the slices on CQ0 (today): one event, both values the same.
    read_cq k: ev0 = event on CQ0 after the slices; CQ k waits for it, then issues every deferred D2H copy and records ev_reads on CQ k.
    The compute stream (CQ0) never waits for the reads: the next chunk's kernels run while the records stream to the host
    (a read command in CQ0 stalls everything queued behind it: +24 ms per 5,120-token chunk measured as pipe vs compute)."""
    ev0 = ttnn.record_event(mesh, 0)
    if read_cq is None:
        return ev0, ev0
    ttnn.wait_for_event(read_cq, ev0)
    for h in handles:
        reader.issue_reads(h, read_cq)
    return ev0, ttnn.record_event(mesh, read_cq)
