"""P_TRACE=1: capture a 5,120-token P chunk (reorder_ids + embed + the layer stack) as a Metal trace and replay it (P_CHUNK_TRACE.md sections 3, 8).

What runs where (one chunk):
  host, eager, every chunk : the host half of DS41PrefillRuntime._run: state binding, SNAPSHOT_ENDS / WINDOW_UNWRITTEN bookkeeping, the chunk's ids
                             (from the request when given: P_IDS_FROM_REQ semantics, else the adapter's read-back), st.note_tokens, model.begin_chunk
                             (window policy, engram hash + lookup + upload on the ENGRAM_ASYNC worker);
  device, traced           : model.reorder_ids(inp_fixed) + model.embed + model.layer(i) for every served layer, reading the chunk's engram rows from
                             FIXED tensors (clones taken inside the trace) and the ids from a FIXED input tensor;
  device, eager, after     : export slices / reads, acks (the caller, as today).
Before a replay the new ids are copied into the fixed input tensor and the new engram rows into the fixed row tensors (CQ0 order: after the previous
replay, before this one).

Position dependence (the reason this is OFF and keyed narrowly): the chunk's per-start values reach the device as RUNTIME ARGUMENTS of the ops
(page_copy / chunk_program `run_prepared(..., [s0, d0, n, nb, ss, ds])`, IdsReorder [iu, cs, valid], update_padded_kv_cache kv_actual_global /
valid_global, ring_indexer_score_dsa chunk_start_idx / kv_len, DeviceScalars.at(start // 32) slices) and every slab address of the slot is a buffer
address: a trace replays the values of its capture. So a trace is only valid for the same (slot, start, end) (`key`), unless the model makes those
values device-resident (P_TRACE_POSINDEP=1 then keys by (slot, kind) only: NOT valid with today's model, kept for that change).

DS41-260 (the replica branch's moe_trace.py rule): a DRAM buffer allocated and freed inside a capture is free afterwards but every replay still writes
it; eager work between replays (export slices, engram uploads, other chunks) can then be overwritten. During a capture every DRAM free is HELD and
every op output KEPT (`Keep`); a graph capture of the same span checks for holes (`holes`); a capture with holes is released and the key runs eager.
"""
import os
import time
from collections import OrderedDict

ON = os.environ.get("P_TRACE", "0") == "1"
SETTLE = int(os.environ.get("P_TRACE_SETTLE", "2"))  # eager runs of a key before its capture (address-keyed programs must have seen the addresses)
MAX = int(os.environ.get("P_TRACE_MAX", "4"))  # traces kept (LRU); each holds its DRAM (measure before raising)
POSINDEP = os.environ.get("P_TRACE_POSINDEP", "0") == "1"


def _dram(ttnn, t) -> bool:
    try:
        return t.is_allocated() and t.memory_config().buffer_type == ttnn.BufferType.DRAM
    except Exception:  # (a host tensor, a view without a buffer, not a tensor)
        return False


class Keep:
    """During a capture: DRAM frees are held (ccl._DEALLOC and ttnn.deallocate) and every top-level op output is kept, so no later allocation can take
    an address a replay writes. L1 frees go through."""

    def __init__(self, ttnn, ccl):
        self.ttnn, self.ccl = ttnn, ccl
        self.kept = []
        self._hook = None

    def _hold_ttnn(self, t, *a, **k):
        if _dram(self.ttnn, t):
            self.kept.append(t)
            return None
        return self._orig_ttnn(t, *a, **k)

    def _hold_ccl(self, t):
        if _dram(self.ttnn, t):
            self.kept.append(t)
            return None
        return self._orig_ccl(t)

    def _post(self, op, args, kwargs, output):
        self.kept.append(output)

    def __enter__(self):
        self._orig_ccl, self._orig_ttnn = self.ccl._DEALLOC[0], self.ttnn.deallocate
        self.ccl._DEALLOC[0] = self._hold_ccl
        self.ttnn.deallocate = self._hold_ttnn
        reg = getattr(self.ttnn, "register_post_operation_hook", None)
        if reg is not None:
            self._hook = reg(self._post)
            self._hook.__enter__()
        return self

    def __exit__(self, *exc):
        if self._hook is not None:
            self._hook.__exit__(*exc)
        self.ccl._DEALLOC[0], self.ttnn.deallocate = self._orig_ccl, self._orig_ttnn
        return False


def holes(graph):
    """Graph-capture nodes -> [(address, size)] of DRAM buffers allocated AND freed inside the span."""
    live, out = {}, []
    for node in graph or ():
        kind = node.get("node_type") if isinstance(node, dict) else None
        if kind not in ("buffer_allocate", "buffer_deallocate"):
            continue
        p = node.get("params", {})
        k = (p.get("device_id"), int(p.get("address", 0)), p.get("type"))
        if kind == "buffer_allocate":
            live[k] = int(p.get("size", 0))
        elif k in live:
            size = live.pop(k)
            if k[2] == "DRAM":
                out.append((k[1], size))
    return out


class Rec:
    __slots__ = ("tid", "inp", "rows", "out", "kept", "replays", "capture_s")


class ChunkTracer:
    """One per P process. ``handle(...)`` runs a chunk traced (capture or replay) and returns True, or returns False: the caller runs it eager."""

    def __init__(self, runtime, kv, mesh, chunk, ttnn=None, ccl=None, settle=None, max_traces=None, posindep=None, log=print):
        if ttnn is None:
            import ttnn as _t

            ttnn = _t
        if ccl is None:
            from models.demos.deepseek_v41_flash_d_p.tt import ccl as _c

            ccl = _c
        self.rt, self.kv, self.mesh, self.chunk, self.ttnn, self.ccl = runtime, kv, mesh, int(chunk), ttnn, ccl
        self.settle = SETTLE if settle is None else int(settle)
        self.max = MAX if max_traces is None else int(max_traces)
        self.posindep = POSINDEP if posindep is None else bool(posindep)
        self.log = log
        self.traces = OrderedDict()  # key -> Rec (LRU order)
        self.seen = {}  # key -> eager runs so far
        self.bad = set()  # keys whose capture failed (eager for good)
        self.stats = {"eager": 0, "ineligible": 0, "captured": 0, "replayed": 0, "capture_failed": 0, "evicted": 0}

    # ---- which chunks can be traced
    def eligible(self, start, end, last):
        m = self.rt.model
        if getattr(self.rt, "gap_feed", None) is not None:
            return False
        if m.engram_on():  # device Engram: begin_chunk enqueues device programs (could be traced too; not this version)
            return False
        if last is not False:  # the tail (decoder layers, snapshots, pull-back) and "not told" chunks stay eager
            return False
        if end - start != self.chunk or start % self.chunk or start < self.chunk:  # full, aligned, continued chunks only (start 0 is its own kind)
            return False
        return True

    def key(self, slot, start, end):
        return (int(slot), "cont") if self.posindep else (int(slot), int(start), int(end))

    # ---- the two halves of DS41PrefillRuntime._run (exact / replay128 mode, host Engram)
    def host_half(self, inp, slot, start, end, last, write_start, req_ids=None):
        from models.demos.deepseek_v41_flash_d_p.tt.attention import prefill_end
        from models.demos.deepseek_v41_flash_d_p.tt.runners.kv_contract import SNAPSHOT_ENDS, WINDOW_UNWRITTEN

        rt, m = self.rt, self.rt.model
        st = rt.state(self.kv, slot)
        m.state = st
        SNAPSHOT_ENDS[int(slot)] = int(end)
        WINDOW_UNWRITTEN[int(slot)] = frozenset(m.decoder) if m.skip_mode == "decode" else frozenset()
        run_end = prefill_end(end)
        if req_ids is not None and run_end <= len(req_ids):
            import torch

            from .ids_from_request import natural_ids

            ids = torch.from_numpy(natural_ids(req_ids, start, run_end, self.chunk))
        else:
            ids = rt._host_ids(inp, start, run_end)
        st.note_tokens(ids, start, run_end)
        m.begin_chunk(ids, start, last=last, write_start=write_start)
        return st, run_end, ids

    def device_half(self, st, inp, start, run_end, ids):
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import on as pos_dynamic

        rt, m = self.rt, self.rt.model
        dev_ids = m.reorder_ids(inp, start, run_end - start) if (pos_dynamic() and rt.layer_ids and rt.layer_ids[0] == 0) else None
        h = None
        for k, i in enumerate(rt.layer_ids):
            if k == 0:
                h = m.embed(ids, start, dev_ids=dev_ids)
            h2 = m.layer(i, h, start, st, end=run_end)
            m.free(h)
            h = h2
        return h

    # ---- engram rows of the chunk: begin_chunk put them in model._engram_dev (new tensors per chunk)
    def _take_rows(self):
        m = self.rt.model
        m.wait_engram()
        rows = dict(m._engram_dev)
        m._engram_dev.clear()
        return rows

    def _capture(self, key, inp, st, run_end, start, ids):
        ttnn, m = self.ttnn, self.rt.model
        rows = self._take_rows()  # this chunk's rows: they become the trace's fixed row tensors
        inp_fixed = ttnn.clone(inp, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # the fixed input tensor (inp itself is freed by the caller)
        orig_take = m.take_engram_rows

        def take(layer):  # inside the capture: a clone of the fixed rows, then the model's own path (TP gather etc.)
            m._engram_dev[layer] = ttnn.clone(rows[layer], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return orig_take(layer)

        keep = Keep(ttnn, self.ccl)
        t0 = time.perf_counter()
        graph = None
        tid = None
        g = getattr(getattr(ttnn, "_ttnn", None), "graph", None)
        m.take_engram_rows = take
        try:
            if g is not None:
                g.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            with keep:
                out = self.device_half(st, inp_fixed, start, run_end, ids)
        except Exception as e:  # noqa: capture refused (new binaries during capture, a write, ...): release, eager for this key
            try:
                if tid is not None:
                    ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                    ttnn.release_trace(self.mesh, tid)
            except Exception:  # noqa
                pass
            try:
                if g is not None:
                    g.end_graph_capture()
            except Exception:  # noqa
                pass
            m.take_engram_rows = orig_take
            self.bad.add(key)
            self.stats["capture_failed"] += 1
            self.log(f"PQ TRACE capture FAILED key={key}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
            # the rows were consumed: put them back so the eager run of this chunk finds them
            m._engram_dev.update(rows)
            return None
        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        if g is not None:
            graph = g.end_graph_capture()
        m.take_engram_rows = orig_take
        hl = holes(graph if isinstance(graph, list) else [])
        if hl:
            ttnn.release_trace(self.mesh, tid)
            self.bad.add(key)
            self.stats["capture_failed"] += 1
            self.log(f"PQ TRACE capture REFUSED key={key}: {len(hl)} DRAM buffer(s) allocated and freed inside the capture {hl[:4]}")
            m._engram_dev.update(rows)
            return None
        r = Rec()
        r.tid, r.inp, r.rows, r.out, r.kept, r.replays, r.capture_s = tid, inp_fixed, rows, out, keep.kept, 0, time.perf_counter() - t0
        self.traces[key] = r
        self.stats["captured"] += 1
        while len(self.traces) > self.max:
            k_old, r_old = self.traces.popitem(last=False)
            self._release(r_old)
            self.stats["evicted"] += 1
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)  # a capture records, it does not run: run it once for this chunk
        self.log(f"PQ TRACE captured key={key} in {r.capture_s*1e3:.1f} ms ({len(keep.kept)} tensors kept); traces {len(self.traces)}")
        return r

    def _replay(self, r, inp):
        ttnn = self.ttnn
        rows = self._take_rows()
        ttnn.copy(inp, r.inp)  # new ids into the fixed input (CQ0 order: after the previous replay)
        for layer, t in rows.items():
            ttnn.copy(t, r.rows[layer])
            ttnn.deallocate(t)
        ttnn.execute_trace(self.mesh, r.tid, cq_id=0, blocking=False)
        r.replays += 1
        self.stats["replayed"] += 1

    def _release(self, r):
        try:
            self.ttnn.release_trace(self.mesh, r.tid)
        except Exception:  # noqa
            pass
        r.kept = None

    def release_all(self):
        for r in self.traces.values():
            self._release(r)
        self.traces.clear()

    # ---- entry point
    def handle(self, inp, kv, slot, start, end, last, write_start, req_ids=None):
        """True = this chunk was run here (captured + run, or replayed); False = the caller must run it eager (runtime.prefill_chunk)."""
        if not self.eligible(start, end, last) or write_start not in (None, start):
            self.stats["ineligible"] += 1
            return False
        k = self.key(slot, start, end)
        if k in self.bad:
            self.stats["eager"] += 1
            return False
        r = self.traces.get(k)
        if r is None and self.seen.get(k, 0) < self.settle:
            self.seen[k] = self.seen.get(k, 0) + 1
            self.stats["eager"] += 1
            return False
        st, run_end, ids = self.host_half(inp, slot, start, end, last, write_start, req_ids)
        if r is None:
            self.rt.model.wait_engram()  # (DS41-261: no engram upload may land during the capture)
            r = self._capture(k, inp, st, run_end, start, ids)
            if r is None:
                # host half already ran (begin_chunk): finish this chunk eager from here
                h = self.device_half(st, inp, start, run_end, ids)
                self.rt.model.free(h)
                self.stats["eager"] += 1
            return True
        self.traces.move_to_end(k)
        self._replay(r, inp)
        return True
