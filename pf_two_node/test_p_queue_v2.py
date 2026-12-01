"""pf2P e2e P half: exact-mode prefill queue + pipelined export + TCP send to D (host-mediated), with a timeline per request.
env: P_IDS, P_PEER (host:port of the receiver; unset = in-process loopback receiver), P_REQS (comma list of prompt lengths), P_MODES (compute,serial,pipe), P_REPEATS, P_MAXSEQ, P_NS."""
import json
import os
import queue
import statistics
import threading
import time

import numpy as np
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node import frames as F
from pf_two_node import p_prefix as PP
from pf_two_node import p_queue_order as QO
from pf_two_node.export import Exporter, RecordReader, TtnnReader, chunk_export_events
from pf_two_node.sender import PSender, RefReceiver
from pf_two_node.test_p_export2 import build, build_kv

REQS = [int(x) for x in os.environ.get("P_REQS", "10000,10000,10000,10000").split(",")]
MODES = os.environ.get("P_MODES", "compute,serial,pipe").split(",")
REPEATS = int(os.environ.get("P_REPEATS", "2"))
MAXSEQ = int(os.environ.get("P_MAXSEQ", "51200"))
NS = int(os.environ.get("P_NS", "4"))
try:
    import subprocess
    P_COMMIT = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
except Exception:  # noqa
    P_COMMIT = "unknown"
PREFIX = os.environ.get("P_PREFIX", "1") == "1"  # 0: never resume (v1 behaviour)
SAME = os.environ.get("P_SAME", "1") == "1"  # zero-compute hit when the prompt ends at the resident cap (needs P_ACK=nosync; T1 [M .46]: bit-identical vs the same-grid control)
SMALL = os.environ.get("P_SMALL", "ckpt")  # T1 [M .46]: ckpt resumes bit-identical vs the same-grid control; cont: T2 ok, T1-cont pending
CKPT_MULTI = os.environ.get("P_CKPT_MULTI", "0") == "1"  # NEW lever (device-untested): keep a ring checkpoint of EVERY turn of the slot (host ~2.5 MiB each)
def live_int(name, default):
    """P_LIVE_FILE (json): per-request override of a few levers for A/B timing inside one loaded process (the load takes 25 min); absent file/key = default."""
    f = os.environ.get("P_LIVE_FILE")
    if f and os.path.exists(f):
        try:
            return int(json.load(open(f)).get(name, default))
        except Exception:  # noqa
            return default
    return default


CKPT_VERIFY = int(os.environ.get("P_CKPT_VERIFY", "0"))
ZC_ENV = os.environ.get("P_ZC", "0") == "1"  # zero-conversion restore (pf_two_node/zc_emit.py): used per session only when D's HELLO_ACK carries "zc"
ZCC = [False]  # the current session's zc state (plan() reads it)
ZEND = [False]  # P_ZC state end: True = the whole prompt (DS41_PREFILL_END=end, D runs no tail), False = today's cap (DS41_PREFILL_END=cap default: the model stops at the cap, D runs the tail [cap, n))
GRID_REUSE = os.environ.get("P_GRID_REUSE", "0") == "1"
grid_reused, grid_read, ck_verified = [0], [0], [0]
CKPT_GRID_MAX = int(os.environ.get("P_CKPT_GRID_MAX", "0"))  # NEW lever: also checkpoints at the chunk starts below this position (shared system prefix), 0 = off
CKPT_MAX = int(os.environ.get("P_CKPT_MAX", "64"))
EVICT_W = float(os.environ.get("P_EVICT_W", "0"))  # cost-aware eviction (0 = LRU): victim = oldest after adding EVICT_W seconds per million cached tokens (keeps expensive-to-rebuild giants; the replay used 100 requests per M tokens = about 300 s per M at 0.3 req/s: P_EVICT_W=300; B=32 proxy 93.9 -> 94.2 %)
XCONV = os.environ.get("P_XCONV", "0") == "1"  # NEW lever (device-untested): first turns restart from another conversation's shared prefix (host copy of rows [0, p) into the new slot)  # deltas below the exact-tail floor: off | cont (continue with the decoder on, needs T2) | ckpt (ring checkpoint at the last chunk start)
NSMALL = int(os.environ.get("P_SLOTS_SMALL", "0"))  # (pfrate 12-01) two slot classes: P_SLOTS large slots at P_MAXSEQ + P_SLOTS_SMALL small slots at P_SMALL_SEQ (a second KV allocation; slots sized by length class)
SMALLSEQ = int(os.environ.get("P_SMALL_SEQ", "256000"))  # (an EVEN number of 5120 chunks: max_seq % chunk == 0 (engine caches) and the ratio-2 compressed rows whole tiles (sparse_attention P.77 assert: 51 chunks = 4080 rows fails))
NSLOT = int(os.environ.get("P_SLOTS", "4"))  # resident P slots (prefix cache): DRAM per slot at 100k is ~0.15 GiB [E]
ACK = os.environ.get("P_ACK", "sink")  # sink: the branch's host-sink ack (device sync per layer); nosync: no sink, reads enqueued behind each chunk
IDS = os.environ["P_IDS"]
PLAN = os.environ.get("P_PLAN", "classic")  # classic: tail at model.last_start; tailfit: tail start moved down to the chunk grid when it fits
PREUP = os.environ.get("P_PREUP", "1") == "1"  # upload every chunk payload of a request before dispatching its first chunk (as the branch driver does)
WARMUP = os.environ.get("P_WARMUP", "1") == "1"  # run two dummy requests (with an exact tail) before connecting to D
CHUNKLOG = os.environ.get("P_CHUNKLOG", "1") == "1"  # per-chunk dispatch times + device completion times in the trace
PEER = os.environ.get("P_PEER")
S = spec()
LBC = {0: list(range(40)), 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
VALID = list(range(40))


EXPORT_CQ = int(os.environ["P_EXPORT_CQ"]) if os.environ.get("P_EXPORT_CQ") else None  # export D2H reads on this command queue (needs the mesh opened with 2 queues); default: reads on CQ0 behind the slices


def _p_mesh_parametrize(fn):
    """mesh_parametrize, but with num_command_queues=2 when P_EXPORT_CQ is set (the harness's own decorator opens one queue)."""
    if EXPORT_CQ is None:
        return mesh_parametrize(timeout_s=6 * 3600)(fn)
    import pytest

    from models.demos.common.bringup.testing.harness import device_params

    fn = pytest.mark.timeout(6 * 3600)(fn)
    fn = pytest.mark.parametrize("device_params", [dict(device_params(S), num_command_queues=2)], indirect=True, ids=["box2cq"])(fn)
    return pytest.mark.parametrize("mesh_device", [tuple(S.mesh)], indirect=True, ids=["x".join(map(str, S.mesh))])(fn)


@_p_mesh_parametrize
def test_p_queue(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    def dram(tag):
        mv = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        print(f"PQ DRAM {tag}: allocated/bank {mv.total_bytes_allocated_per_bank/2**20:.0f} MiB free/bank {mv.total_bytes_free_per_bank/2**20:.0f} MiB (= {mv.total_bytes_free_per_bank*8/2**30:.2f} GiB free per chip)", flush=True)

    dram("before build")
    t0 = time.time()
    runtime, kv = build(mesh_device, NSLOT, MAXSEQ, chunk)
    dram(f"after build (P_SLOTS={NSLOT}, max_seq {MAXSEQ}); engram_on={runtime.model.engram_on()}")
    kv_small = None
    if NSMALL:  # (pfrate 12-01) the small class: its own engine caches (slabs of SMALLSEQ positions per slot); global slot g >= NSLOT -> (kv_small, g - NSLOT)
        assert SMALLSEQ % (2 * chunk) == 0 and SMALLSEQ < MAXSEQ, ("P_SMALL_SEQ must be an even number of chunks", SMALLSEQ, chunk, MAXSEQ)
        assert os.environ.get("P_TRACE", "0") != "1" and os.environ.get("P_TABLE", "0") != "1", "P_SLOTS_SMALL: the chunk tracer / the UMD table know one KV allocation only"
        kv_small = build_kv(mesh_device, NSMALL, SMALLSEQ, chunk)
        # (.45 12-01 [M]: runtime.state() builds a slot's DS41DeviceState with the RUNTIME's max_seq (1M): its compressor asserts slab rows == max_seq's rows (4080 vs 16320).
        # The small slots' states are built here with SMALLSEQ and cached where runtime.state() looks them up: key (id(kv), slot))
        assert hasattr(runtime, "_states") and hasattr(runtime.model, "new_state"), "P_SLOTS_SMALL needs the adapter's state cache (runners/adapter.py state())"
        for j_ in range(NSMALL):
            runtime._states[(id(kv_small), j_)] = runtime.model.new_state(SMALLSEQ, slabs=kv_small.contract.slabs(j_), keep_history=False)
        dram(f"after the small-slot KV (P_SLOTS_SMALL={NSMALL}, P_SMALL_SEQ {SMALLSEQ})")

    def KV(g):
        """global slot -> (engine caches, the slot inside them)"""
        return (kv, int(g)) if int(g) < NSLOT else (kv_small, int(g) - NSLOT)

    NALL = NSLOT + NSMALL
    SLOT_CAPS = [MAXSEQ] * NSLOT + [SMALLSEQ] * NSMALL
    s3cap, s3_resident, s3_tapbuf = None, {}, {}
    S3_LATE = os.environ.get("P_ZC_S3_DEFER", "1") == "late"  # (pfrate 12-01: take() after the window sync instead of right after the last chunk: the device wait is paid once)
    if ZC_ENV and os.environ.get("P_ZC_S3", "0") == "1":  # taps / head inputs / prev_cs at n captured in the last chunk (pf_two_node/zc_s3.py)
        from pf_two_node.zc_s3 import S3Capture

        s3cap = S3Capture(runtime)
        print("PQ ZC S3 capture installed (taps L37-39, head inputs, prev_cs L2/8/14)", flush=True)
    tracer = None
    if os.environ.get("P_TRACE", "0") == "1":  # chunk trace (pf_two_node/chunk_trace.py): full continued chunks of a (slot, start, end) seen P_TRACE_SETTLE times are captured, then replayed
        from pf_two_node.chunk_trace import ChunkTracer

        tracer = ChunkTracer(runtime, kv, mesh_device, chunk, log=lambda s_: print(s_, flush=True))
        print(f"PQ P_TRACE=1: settle {tracer.settle}, max traces {tracer.max}, position-independent keys {tracer.posindep}", flush=True)
    if os.environ.get("P_CKPT_FAST") in ("0", "1"):  # lazy ring shards for the host ring checkpoints (pf_two_node/ckpt_fast.py); "0" installs it switched off (live key ckpt_fast turns it on)
        from pf_two_node import ckpt_fast

        ckpt_fast.install(live=lambda: bool(live_int("ckpt_fast", int(os.environ.get("P_CKPT_FAST", "0")))))
    if os.environ.get("P_IDS_FROM_REQ", "0") == "1":  # skip the blocking device read-back of the chunk ids (pf_two_node/ids_from_request.py); P_IDS_VERIFY=K checks the first K chunks
        from pf_two_node import ids_from_request

        ids_from_request.install(runtime)
        print(f"PQ P_IDS_FROM_REQ=1: chunk ids taken from the request (verify first {os.environ.get('P_IDS_VERIFY', '0')} chunks against the read-back)", flush=True)
    model = runtime.model
    print(f"PQ build+compile {time.time()-t0:.1f} s skip_mode={model.skip_mode}", flush=True)
    assert model.skip_mode == "exact"
    dmap = C.device_map(mesh_device, str(tmp_path / "device_map.json"))
    if os.environ.get("P_SERVE") == "1" and os.environ.get("P_TABLE", "1") == "0":
        # serving reads records through TtnnReader (slabs), never through the UMD table: skip the table export (a table.set per entry: minutes and
        # host RAM at tens of slots / 100k+ tokens)
        reader = None
    else:
        path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40)
        reader = RecordReader(path, dmap)
    # which mesh coordinates hold the 8 chips that have direct links to the peer host (P-side gateway chips)
    gw = {x.strip().lower() for x in open("/mnt/tt-data/ssinghal/dsv4-logs/program/pf_bringup/topo/asic_45.txt")}
    gwi = [0, 8, 15, 17, 22, 23, 28, 30]
    gw = {x.strip().lower() for i, x in enumerate(open("/mnt/tt-data/ssinghal/dsv4-logs/program/pf_bringup/topo/asic_45.txt")) if i in gwi}
    grid = []
    for r in range(tuple(mesh_device.shape)[0]):
        row = []
        for c in range(tuple(mesh_device.shape)[1]):
            f = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            uid = dmap[(int(f.mesh_id), int(f.chip_id))]
            row.append("G" if f"{uid:016x}" in gw else ".")
        grid.append("".join(row))
    print(f"PQ gateway chips (G = direct link to peer host) by mesh coordinate (row r = SP row, col c = TP col): {grid}", flush=True)

    base = np.asarray(json.load(open(IDS))["token_ids"], dtype=np.int64)

    def prompt(k, n):
        return np.take(base, k * 100003 + np.arange(n), mode="wrap")

    def plan(n, align=0, base=0, end_to=None):
        end = n - 1
        if end_to is not None:  # (P_ZC_HALO_M: the first part of a split no-tail request ends at m exactly, as a tail-mode request would)
            end = int(end_to)
        elif ZCC[0] and ZEND[0]:  # P_ZC no-tail: compute the WHOLE prompt (D runs no tail): end = cap = n
            end = n
        elif align:
            end = end // align * align  # D's tail must start on its 512 grid (pf2D Q-2a): actual_end = (N-1)//512*512
        from pf_two_node import p_plan as PL

        return end, (end if (ZCC[0] and ZEND[0]) or end_to is not None else end // 64 * 64), PL.chunks_to(end, base, chunk, model.last_start, tailfit=(PLAN == "tailfit"))

    rx = None
    if PEER:
        host, port = PEER.split(":")
        port = int(port)
    else:
        rx = RefReceiver(ns=NS)
        host, port = "127.0.0.1", rx.port
    rid_counter = [1000]
    trs = [TtnnReader(*KV(s_)) for s_ in range(NALL)]  # one per slot: the slab views are per (slot, layer); global slot index over both classes
    tr = trs[0]  # finalize/release do not depend on the slot
    cur = {"ex": None, "pending": [], "cap": 0, "slot": 0}

    def flush_pending(jobs):
        for layer, ps, pe, h in cur["pending"]:
            tr.release(h)  # main thread (the runtime synced before this callback: the copies are complete)
            jobs.put(("ackh", cur["ex"], layer, ps, pe, h))
        cur["pending"].clear()

    done_q = queue.Queue()

    def drain_done():
        while True:
            try:
                hs_ = done_q.get_nowait()
            except queue.Empty:
                return
            for _l, _a, _b, h in hs_:
                tr.release(h)

    def after_chunk(ex, lo, hi, last, rid, record_end):
        """nosync mode: enqueue (behind the chunk's kernels, in device order) the slices + non-blocking D2H copies of every layer with data, then an event;
        the worker waits for the event on its own thread, finalizes the bytes and exports. No host sync on the main thread."""
        drain_done()
        ce = min(-(-hi // 32) * 32 if cur.get("zc") else hi, cur["cap"])  # P_ZC: records are read to ceil32 (the exporter keeps the complete groups up to n)
        lastc = ce >= cur["cap"]
        hs_ = []
        lo_e = max(lo, cur.get("ship_from", 0))  # delta shipping: D already holds [0, ship_from)
        for layer in range(40):
            hist = any(layer in LBC[c] for c in (1, 2, 3, 4)) and ce > lo_e
            snap = lastc and layer in VALID and not cur.get("zc")  # P_ZC ships the window state at n (HALO/RING from ring_host(n)), not the snapshots
            if hist or snap:
                hs_.append((layer, lo_e, hi, trs[cur["slot"]].start_layer(layer, lo_e, ce, LBC, chunk, snap, defer_read=EXPORT_CQ is not None)))
        ev = chunk_export_events(ttnn, mesh_device, trs[cur["slot"]], [h_ for _l, _a, _b, h_ in hs_], EXPORT_CQ)
        jobs_ref[0].put(("chunk", ex, hs_, ev, rid, record_end))

    def catch_up(ex, lo, hi, rid):
        """records of rows [lo, hi) that a RESUMED request does not recompute (they sit in the slot since the earlier request): enqueue their reads first"""
        drain_done()
        hs_ = []
        if cur.get("zc"):
            hi = -(-hi // 32) * 32  # P_ZC: whole 32-token records (the exporter keeps the complete groups up to n)
        for layer in (2, 8, 14, 20):
            hs_.append((layer, lo, hi, trs[cur["slot"]].start_layer(layer, lo, hi, LBC, chunk, False, defer_read=EXPORT_CQ is not None)))
        ev = chunk_export_events(ttnn, mesh_device, trs[cur["slot"]], [h_ for _l, _a, _b, h_ in hs_], EXPORT_CQ)
        jobs_ref[0].put(("chunk", ex, hs_, ev, rid, False))

    jobs_ref = [None]

    class Sink(LayerCompletionSink):
        jobs = None

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            if cur["ex"] is None:
                return
            for layer in range(layer_start, layer_end):
                flush_pending(Sink.jobs)
                ce = min(int(pos_end), cur["cap"])
                last = ce >= cur["cap"]
                hist = any(layer in LBC[c] for c in (1, 2, 3, 4)) and ce > pos_start
                snap = last and layer in VALID
                if hist or snap:
                    cur["pending"].append((int(layer), int(pos_start), int(pos_end), trs[cur["slot"]].start_layer(int(layer), int(pos_start), ce, LBC, chunk, snap)))

    sink = Sink()
    runtime.set_layer_completion_sink(sink if ACK == "sink" else None)

    def run_queue(mode, rid0, keep_last=False):
        """One queue of requests REQS. Returns per-request timeline dicts + queue summary."""
        sender = None
        jobs = queue.Queue(maxsize=512)
        Sink.jobs = jobs
        jobs_ref[0] = jobs
        tl = {}
        stall = [0.0]
        net = mode in ("serial", "pipe")
        if net:
            sender = PSender(host, port, NS, hello={"proto": 1, "node": "P", "streams_wanted": NS, "mode": "exact"})

        def worker():
            while True:
                it = jobs.get()
                if it is None:
                    return
                kind = it[0]
                if kind == "ack":
                    _, ex, layer, ps, pe, pre = it
                    ex.on_layer_ack(layer, ps, pe, pre)
                elif kind == "ackh":
                    _, ex, layer, ps, pe, h = it
                    ex.on_layer_ack(layer, ps, pe, tr.finalize(h, chunk, free=False))
                elif kind == "chunk":
                    _, ex, hs_, ev, rid_, record_end = it
                    ttnn.event_synchronize(ev[0])
                    if record_end:
                        tl[rid_]["t_pf_end"] = time.perf_counter()
                    if ev[1] is not ev[0]:
                        ttnn.event_synchronize(ev[1])  # P_EXPORT_CQ: the D2H copies on the other queue are done
                    for layer, ps, pe, h in hs_:
                        if mode == "enq":
                            continue  # stage: device slices + D2H copies only
                        pre = tr.finalize(h, chunk, free=False)
                        if mode != "fin":
                            ex.on_layer_ack(layer, ps, pe, pre)
                    done_q.put(hs_)
                elif kind == "ctl":
                    sender.send(it[1])
                elif kind == "end":
                    _, ex, rid = it
                    sender.send(F.pack_json(F.T_REQ_END, ex.end_payload(), rid))
                    tl[rid]["t_end_sent"] = time.perf_counter()

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        for x in trs:
            x.t_read = x.t_start = 0.0
            x.nbytes = 0
        tq0 = time.perf_counter()
        last_ex = None
        for i, n in enumerate(REQS):
            rid = rid0 + i
            slot = i % 2
            ids = prompt(i, n)
            end, cap, chunks = plan(n)
            tl[rid] = dict(i=i, n=n, cap=cap, chunks=len(chunks))
            if mode != "compute":
                first = [None]

                def send(fr, first=first, rid=rid):
                    if first[0] is None and int.from_bytes(fr[6:8], "little") == F.T_REC:
                        first[0] = time.perf_counter()
                        tl[rid]["t_first_sent"] = first[0]
                    if net:
                        sender.send(fr)
                    tl[rid]["t_last_sent"] = time.perf_counter()

                ex = Exporter(reader, slot, rid, cap, LBC, VALID, send, keep=(keep_last and i == len(REQS) - 1))
                cur.update(ex=ex, cap=cap, slot=slot)
                if net:
                    jobs.put(("ctl", F.pack_json(F.T_REQ_BEGIN, {"request_id": rid, "n": n, "mode": "exact", "cap": cap, "window_valid_layers": VALID}, rid)))
            else:
                cur.update(ex=None, cap=cap, slot=slot)
            pre_in = [C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp)) for lo, hi, _l in chunks] if PREUP else None
            ttnn.synchronize_device(mesh_device)
            tl[rid]["t_start"] = time.perf_counter()
            for k_, (lo, hi, last) in enumerate(chunks):
                inp = pre_in[k_] if PREUP else C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
                runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=rid, last=last, global_write_start=lo, req_ids=ids)
                ttnn.deallocate(inp)
                if ACK == "nosync" and mode != "compute":
                    after_chunk(ex, lo, hi, last, rid, last)
            if ACK == "nosync" and mode != "compute":
                pass  # t_pf_end is stamped by the worker when the last chunk's event completes
            else:
                ttnn.synchronize_device(mesh_device)
                if mode != "compute":
                    flush_pending(jobs)
                tl[rid]["t_pf_end"] = time.perf_counter()
            if mode != "compute":
                t = time.perf_counter()
                if net:
                    jobs.put(("end", ex, rid))
                stall[0] += time.perf_counter() - t
                last_ex = ex
                if mode == "serial":
                    sender.wait_done(rid)
        if net:
            for rid in tl:
                tl[rid]["t_done"], typ = sender.wait_done(rid)
                tl[rid]["ok"] = typ == F.T_REQ_DONE
        t_all = time.perf_counter()
        jobs.put(None)
        th.join()
        drain_done()
        out = dict(mode=mode, wall=max([v.get("t_done", v["t_pf_end"]) for v in tl.values()]) - tq0, pf_wall=tl[rid0 + len(REQS) - 1]["t_pf_end"] - tq0,
                   tokens=sum(v["n"] for v in tl.values()), tr_dispatch=sum(x.t_start for x in trs), tr_finalize=sum(x.t_read for x in trs), sent=(sender.nbytes if sender else 0))
        for rid, v in sorted(tl.items()):
            s = f"PQ {mode:7s} rid={rid} N={v['n']} cap={v['cap']} chunks={v['chunks']} start={v['t_start']-tq0:7.3f} pf_end={v['t_pf_end']-tq0:7.3f} (compute {v['t_pf_end']-v['t_start']:.3f} s)"
            if net:
                s += (f" first_rec_sent={v['t_first_sent']-tq0:7.3f} end_sent={v['t_end_sent']-tq0:7.3f} done={v['t_done']-tq0:7.3f}"
                      f" | pf_end->done {v['t_done']-v['t_pf_end']:.3f} s, start->done {v['t_done']-v['t_start']:.3f} s ok={v['ok']}")
            print(s, flush=True)
        print(f"PQ {mode:7s} QUEUE wall {out['wall']:.3f} s for {out['tokens']} tokens = {out['tokens']/out['wall']:.0f} tok/s (prefill-only wall of the last request end {out['pf_wall']:.3f} s); "
              f"main-thread ttnn dispatch {out['tr_dispatch']:.3f} s + finalize {out['tr_finalize']:.3f} s, bytes sent {out['sent']}", flush=True)
        if sender:
            sender.close()
        return out, last_ex

    last_ex = None
    results = {}
    for rep in range(REPEATS):
        for mode in MODES:
            keep = mode == MODES[-1] and rep == REPEATS - 1
            res, lex = run_queue(mode, rid_counter[0], keep_last=keep)
            rid_counter[0] += 100
            results.setdefault(mode, []).append(res["wall"])
            if lex is not None and keep:
                last_ex = lex
    for m, v in results.items():
        print(f"PQ SUMMARY {m}: walls {[round(x,3) for x in v]} mean {statistics.mean(v):.3f} s = {sum(REQS)/statistics.mean(v):.0f} tok/s", flush=True)
    if rx is not None:
        print(f"PQ loopback receiver verified: {[ (l['rid'], l['ok']) for l in rx.log]}", flush=True)


    # correctness of the last pipelined request: exported bytes vs a fresh re-read of all chips, and the snapshots vs the model's ring
    ex = last_ex
    if ex is None:
        print("PQ (no experiment queue run: correctness block skipped)", flush=True)
        results = {}
    if ex is not None:
        slot = (len(REQS) - 1) % 2
        bad = mism = nrec = 0
        for (cfg, layer), data in sorted(ex.data.items()):
            rb = F.CFG[cfg][3]
            poss = range(0, 128, 32) if cfg == 0 else range(0, ex.cap, 32)
            for i, p in enumerate(poss):
                raw, n_m, _ = reader.record(cfg, slot, layer, p, all_chips=True)
                nrec += 1
                mism += n_m
                bad += raw != bytes(data[i * rb : (i + 1) * rb])
        print(f"PQ re-read of the last pipelined request (all chips): {nrec} records, differ {bad}, replica mismatches {mism}", flush=True)
        assert bad == 0 and mism == 0
        st = runtime.state(kv, slot)
        okr = all(torch.equal(torch.frombuffer(bytearray(bytes(ex.data[(0, l)])), dtype=torch.bfloat16).reshape(128, 512).float(), st.window[l].ring_host(ex.cap).float()) for l in VALID)
        print(f"PQ snapshots of 40 layers equal the model ring: {okr}", flush=True)
        assert okr
        print("PQ DONE", flush=True)

    if os.environ.get("P_SERVE") == "1":
        from pf_two_node.frames import unpack_prefill_req
        import queue as _q

        dh, dp = os.environ["P_DPEER"].split(":")
        hello = {"proto": 1, "node": "P", "model": "deepseek_v41_flash", "layers": 40, "first_layer": 0, "chunk": chunk, "max_seq": MAXSEQ, "record": 32,
                 "cfgs": [{"id": c, "name": F.CFG[c][0], "rec_bytes": F.CFG[c][3], "layers": LBC[c]} for c in range(5)], "modes": ["exact"], "fmt": "raw",
                 "crc": True, "streams_wanted": NS, "checkpoint": "deepseek-v41-flash-1017", "branch": "e9d1913", "slots": NSLOT, "slots_small": NSMALL, "small_seq": SMALLSEQ, "prefix_cache": PREFIX, "small_delta": SMALL, "ckpt_multi": CKPT_MULTI, "xconv": XCONV, "ckpt_grid_max": CKPT_GRID_MAX, "evict_w": EVICT_W, "epoch": os.urandom(4).hex()}
        _qo_seen, _qo_cache = {}, {}  # P_SDF queue order state (pf_two_node/p_queue_order.py)
        _zend_saved = [None]
        idle_limit = float(os.environ.get("P_SERVE_IDLE", "3600"))
        max_serve = int(os.environ.get("P_SERVE_MAX", "1000"))
        served = 0
        store = PP.ResidentStore(NALL, MAXSEQ, slot_caps=SLOT_CAPS, chunk=chunk, enabled=PREFIX, small=SMALL, allow_same=(ACK == "nosync" and SAME), multi=CKPT_MULTI, xconv=XCONV, grid_max=CKPT_GRID_MAX, ckpt_max=CKPT_MAX, evict_w=EVICT_W)  # resident prefixes (pfpc: pf_two_node/p_prefix.py); a P restart = a new epoch = empty store
        last_served = None
        if WARMUP:
            # first execution of the exact tail (decoder layers 20-39) and of the export slices compiles programs (3.2 s measured): pay it here, not in a request
            tw0 = time.perf_counter()
            for wslot in [0] + ([NSLOT] if NSMALL else []):  # (P_SLOTS_SMALL: the small class's slabs have their own shapes: warm a small slot too)
              wkv, wloc = KV(wslot)
              for wn in (12000, 33000):
                wend, wcap, wch = plan(wn, 512)
                wids = prompt(0, wn)
                cur.update(ex=None, cap=wcap, slot=wslot)
                ttnn.synchronize_device(mesh_device)
                for lo, hi, last in wch:
                    winp = C.payload_tensor(mesh_device, R.server_payload(wids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
                    runtime.prefill_chunk(winp, wkv, slot_id=wloc, actual_start=lo, actual_end=hi, request_id=900000 + wn, last=last, global_write_start=lo, req_ids=wids)
                    ttnn.deallocate(winp)
                ttnn.synchronize_device(mesh_device)
                if ACK == "nosync":
                    for lo, hi, last in (wch[0], wch[-1]):
                        hs_w = [trs[wslot].start_layer(layer, lo, min(hi, wcap), LBC, chunk, last and layer in VALID) for layer in range(40)]
                        ttnn.synchronize_device(mesh_device)
                        for h_w in hs_w:
                            trs[wslot].release(h_w)
                print(f"PQ WARMUP slot {wslot} N={wn} chunks={len(wch)} done at +{time.perf_counter()-tw0:.1f} s", flush=True)
            cur.update(ex=None, cap=0, slot=0)
        dram("after warm-up")
        t0s = time.perf_counter()
        if os.environ.get("P_SEED_IDS") and PREFIX:  # pre-seed: compute a known shared prefix (system / tool prompt) into a pinned base slot at startup; first turns resume from it (needs P_XCONV=1 + P_SMALL=ckpt)
            sp_ = os.environ["P_SEED_IDS"]
            sids = np.load(sp_) if sp_.endswith(".npy") else np.asarray(json.load(open(sp_))["token_ids"] if sp_.endswith(".json") else [int(x) for x in open(sp_).read().split()], dtype=np.int64)
            sdec = store.begin(sids, len(sids), 512)
            assert sdec is not None and sdec.kind == "cold", "seed must start cold"
            sst = runtime.state(*KV(sdec.slot))
            sck, sck_at, sextra = None, None, {}
            for lo, hi, last in sdec.chunks:
                if CKPT_GRID_MAX and not last and 0 < lo <= CKPT_GRID_MAX and lo % chunk == 0:
                    ttnn.synchronize_device(mesh_device)
                    sextra[lo] = {l_: sst.window[l_].ring_host(lo).float().clone() for l_ in range(20)}
                if last:
                    ttnn.synchronize_device(mesh_device)
                    sck, sck_at = {l_: sst.window[l_].ring_host(lo).float().clone() for l_ in range(20)}, lo
                inp = C.payload_tensor(mesh_device, R.server_payload(sids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
                runtime.prefill_chunk(inp, KV(sdec.slot)[0], slot_id=KV(sdec.slot)[1], actual_start=lo, actual_end=hi, request_id=0, last=last, global_write_start=lo)
                ttnn.deallocate(inp)
            ttnn.synchronize_device(mesh_device)
            store.commit(sdec, sids, ckpt=sck, ckpt_pos=sck_at, extra=sextra or None)
            store.slots[sdec.slot].pins = 1  # never evicted
            print(f"PQ SEED slot {sdec.slot}: {len(sids)} ids, cap {sdec.cap}, {len(sextra)} grid checkpoints (xconv {XCONV})", flush=True)
        t_idle = time.time()
        stop_all = False
        while not stop_all and time.time() - t_idle < idle_limit and served < max_serve:
            # ---- one SESSION with D: connect (retry every 5 s), serve until the connection breaks, then reconnect
            t_w = time.time()
            sender = None
            while sender is None:
                try:
                    sender = PSender(dh, int(dp), NS, hello=hello)
                except (ConnectionError, OSError, TimeoutError, AssertionError) as e_:
                    if time.time() - t_w > float(os.environ.get("P_CONNECT_WAIT", "7200")):
                        stop_all = True
                        break
                    time.sleep(5)
            if sender is None:
                break
            zc_cfg = (getattr(sender, "ack", {}) or {}).get("zc") if ZC_ENV else None
            if zc_cfg:
                from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as _st

                ZEND[0] = _st.get("PREFILL_END") == "end"  # end: state at n (no tail on D); cap (default): state at today's cap, D runs the tail [cap, n)
            else:
                ZEND[0] = False
            if bool(zc_cfg and ZEND[0]) != store.zc:  # entries of the other end rule describe different end points: start the store empty
                store.slots = [None] * store.n
            ZCC[0] = bool(zc_cfg)
            store.zc = bool(ZCC[0] and ZEND[0])  # (tail mode keeps today's store: entries at the 64-multiple caps)
            print(f"PQ ZC session: {('ON state end=' + ('n (no tail)' if ZEND[0] else 'cap (D runs the tail)') + ' S3=' + str(int(s3cap is not None and ZEND[0])) + ' geometry ' + str(zc_cfg)) if zc_cfg else 'off (v1 records)'}", flush=True)
            if zc_cfg and s3cap is not None and not ZEND[0]:
                print("PQ ZC: P_ZC_S3=1 ignored in tail mode (taps / head inputs / prev_cs are no-tail records; D runs the tail)", flush=True)
            jobs = _q.Queue(maxsize=512)
            Sink.jobs = jobs
            jobs_ref[0] = jobs
            cur["pending"].clear()
            drain_done()
            tl = {}
            wfail = []

            prof0 = [dict(tr.prof)]

            LANES = max(1, int(os.environ.get("P_EXPORT_LANES", "1")))  # pfrate 11-30: >1 = per-request host export lanes (a full-state export never delays another request's records)

            def handle_dev(it):
                """device side of a job (event waits, ttnn finalize of the host copies; one thread, in order) -> the host items it produces"""
                if it[0] == "chunk":
                    _, ex_, hs_, ev, rid_, record_end = it
                    _tw0 = time.perf_counter()
                    ttnn.event_synchronize(ev[0])
                    ex_.wait_s = getattr(ex_, "wait_s", 0.0) + time.perf_counter() - _tw0
                    tl[rid_].setdefault("chunk_done", []).append(time.perf_counter())
                    if record_end:
                        tl[rid_]["t_pf_end"] = time.perf_counter()
                    if ev[1] is not ev[0]:
                        ttnn.event_synchronize(ev[1])  # P_EXPORT_CQ: the D2H copies on the other queue are done
                    out_ = []
                    for layer, ps, pe, h in hs_:
                        _tf0 = time.perf_counter()
                        _pre = tr.finalize(h, chunk, free=False)
                        out_.append(("ackf", ex_, layer, ps, pe, _pre, time.perf_counter() - _tf0))
                    done_q.put(hs_)
                    return out_
                if it[0] == "ackh":
                    _, ex_, layer, ps, pe, h = it
                    _tf0 = time.perf_counter()
                    _pre = tr.finalize(h, chunk, free=False)
                    return [("ackf", ex_, layer, ps, pe, _pre, time.perf_counter() - _tf0)]
                return [it]

            def handle_host(it, sender=sender, tl=tl):
                if True:
                    if True:
                        if it[0] == "ack":
                            _, ex_, layer, ps, pe, pre = it
                            ex_.on_layer_ack(layer, ps, pe, pre)
                        elif it[0] == "ackf":
                            _, ex_, layer, ps, pe, pre, fin_dt = it
                            _tf1 = time.perf_counter()
                            ex_.on_layer_ack(layer, ps, pe, pre)
                            ex_.fin_s = getattr(ex_, "fin_s", 0.0) + fin_dt
                            ex_.ack_s = getattr(ex_, "ack_s", 0.0) + time.perf_counter() - _tf1
                        elif it[0] == "zcwin":
                            it[1].window(it[2])
                        elif it[0] == "zcs3":
                            it[1].s3(it[2])
                        elif it[0] == "zchalom":
                            it[1].halo_m(it[2], it[3])
                        elif it[0] == "ctl":
                            prof0[0] = dict(tr.prof)  # finalize profile at the start of the request
                            sender.send(it[1])
                        elif it[0] == "end":
                            _, ex_, rid = it
                            now_ = time.perf_counter()
                            v_ = tl[rid]
                            arr_ = sender.arrival.get(rid, (time.time(), v_.get("t_start", now_)))
                            body_ = ex_.end_payload()
                            body_.update({
                                "t_req_recv_wall": arr_[0],
                                "queue_wait_s": round(v_["t_start"] - arr_[1], 4),
                                # compute_s = start -> device done (nosync: the last chunk's event; sink: after the final sync); the old
                                # value was start -> end of dispatch, which in nosync mode excludes the device tail
                                "compute_s": round(v_.get("t_pf_end", v_.get("t_dispatch_end", now_)) - v_["t_start"], 4),
                                "dispatch_s": round(v_.get("t_dispatch_end", now_) - v_["t_start"], 4),
                                "prep_s": round(v_.get("prep_s", 0.0), 4),
                                "export_s": round(now_ - v_.get("t_pf_end", v_.get("t_dispatch_end", now_)), 4),
                                "end_lane_wait_s": round(now_ - v_["t_end_enq"], 4) if v_.get("t_end_enq") else None,
                                "s3_s": v_.get("s3_s"), "s3_prof": v_.get("s3_prof"), "zc_window_s": v_.get("zc_window_s"), "halo_m_s": v_.get("halo_m_s"),
                                "chunk_disp_ms": [round(x * 1e3, 1) for x in v_.get("chunk_disp", [])] if CHUNKLOG else [],
                                "chunk_done_ms": [round((x - v_["t_start"]) * 1e3, 1) for x in v_.get("chunk_done", [])] if CHUNKLOG else [],
                                "plan": PLAN,
                                # worker-thread time per request: waiting for the device event, finalize (ttnn.to_torch of the host copies), framing+crc+send (send_s = inside sendall/credit wait)
                                "export_stats": {"fin_prof": {k_: round(v_ - prof0[0].get(k_, 0), 3) for k_, v_ in tr.prof.items()}, "wait_s": round(getattr(ex_, "wait_s", 0.0), 3), "finalize_s": round(getattr(ex_, "fin_s", 0.0), 3), "ack_s": round(getattr(ex_, "ack_s", 0.0), 3), "send_s": round(ex_.send_s, 3)},
                                "resumed_from": v_.get("resumed_from", 0),
                                "resident_hit": v_.get("resident_hit", False),
                                "resume_kind": v_.get("resume_kind", "cold"),
                                "cold_lcp": v_.get("cold_lcp"),  # (pfrate 12-01: a cold request's longest shared prefix with a resident entry + its best checkpoint: the xconv headroom)
                                "evicted": v_.get("evicted", []),
                                "ship_from": v_.get("ship_from", 0),
                                "n_chunks": v_.get("chunks", 0),
                                "p_commit": P_COMMIT,
                            })
                            print("PQ ENDSTATS " + json.dumps({k: body_.get(k) for k in ("request_id", "cap", "resumed_from", "ship_from", "n_chunks", "queue_wait_s", "compute_s", "dispatch_s", "prep_s", "export_s", "chunk_disp_ms", "chunk_done_ms", "export_stats", "total_bytes", "s3_s", "s3_prof", "zc_window_s", "halo_m_s", "resume_kind", "cold_lcp")}), flush=True)
                            sender.send(F.pack_json(F.T_REQ_END, body_, rid))
                            tl[rid]["t_end_sent"] = time.perf_counter()

            def rid_of(it):
                if it[0] == "ctl":
                    return F.HDR.unpack_from(it[1], 0)[4]
                return getattr(it[1], "rid", None)

            def worker(jobs=jobs, wfail=wfail):
                router = None
                if LANES > 1:
                    from pf_two_node.export_lanes import LaneRouter

                    def _lane_err(e_):
                        wfail.append(repr(e_))
                        print(f"PQ SERVE export lane error (session will be re-established): {e_!r}", flush=True)

                    router = LaneRouter(LANES, handle_host, rid_of, on_error=_lane_err)
                while True:
                    it = jobs.get()
                    if it is None:
                        if router is not None:
                            router.close()
                        return
                    if wfail:
                        if it[0] == "chunk":  # (session dead: the device events are still waited for so the slices can be freed)
                            try:
                                ttnn.event_synchronize(it[3][0])
                                ttnn.event_synchronize(it[3][1])
                            except Exception:
                                pass
                            done_q.put(it[2])
                        continue
                    try:
                        for x in handle_dev(it):
                            if router is None:
                                handle_host(x)
                            else:
                                router.put(x, last=x[0] == "end")
                    except Exception as e_:  # connection broke or D closed: remember, finish draining
                        wfail.append(repr(e_))
                        print(f"PQ SERVE worker error (session will be re-established): {e_!r}", flush=True)
                        if it[0] == "chunk":
                            try:
                                ttnn.event_synchronize(it[3][0])
                                ttnn.event_synchronize(it[3][1])
                            except Exception:
                                pass
                            done_q.put(it[2])

            wth = threading.Thread(target=worker, daemon=True)
            wth.start()
            print(f"PQ SERVE READY on .45: connected to D {dh}:{dp}, waiting for PREFILL_REQ (idle limit {idle_limit:.0f} s, served so far {served})", flush=True)
            from pf_two_node import stall_watch as SW

            SW.start(os.path.join(os.environ.get("P_STALL_DIR", "/tmp"), f"p_stall_{os.getpid()}.txt"))
            t_idle = time.time()
            while time.time() - t_idle < idle_limit and served < max_serve:
                if sender.err is not None or wfail:
                    print(f"PQ SERVE session broken ({sender.err!r} {wfail}): reconnecting", flush=True)
                    break
                _fl = live_int("flush", 0)  # (pf2X 11-30 drain rule: bump "flush" in P_LIVE_FILE to empty the resident store before an AgentX window)
                if _fl != store.stats.get("flush_token", 0):
                    store.stats["flush_token"] = _fl
                    _n_fl = store.flush()
                    for s_ in [s_ for s_ in s3_resident if store.slots[s_] is None]:  # P_ZC: the host S3 copies of the emptied slots
                        del s3_resident[s_]
                    for s_ in [s_ for s_ in s3_tapbuf if store.slots[s_] is None]:
                        del s3_tapbuf[s_]
                    print(f"PQ FLUSH token={_fl}: {_n_fl} resident slots emptied, {store.resident()} left, queued requests {sum(1 for e_ in sender.events if e_[0] == F.T_PREFILL_REQ)}", flush=True)
                try:
                    typ, rid, payload = QO.wait_best(sender, {F.T_PREFILL_REQ, F.T_ABORT}, 5, F.T_ABORT, _qo_seen, _qo_cache, float(os.environ.get("P_SDF_AGE", "2000")), os.environ.get("P_SDF", "0") == "1", log=lambda m_: print(m_, flush=True))
                except TimeoutError:
                    continue
                if typ == F.T_ABORT:
                    with sender.cv:  # (a request D gave up before P started it: never computed)
                        _q_before = len(sender.events)
                        sender.events[:] = [e_ for e_ in sender.events if not (e_[0] == F.T_PREFILL_REQ and e_[1] == rid)]
                    print(f"PQ ABORT from D rid={rid} {bytes(payload)[:120]!r}: {_q_before - len(sender.events)} queued request(s) dropped, later frames of it not sent (dropped so far {sender.dropped})", flush=True)
                    continue
                _dec_ref, _orig_check_req = [None], model._check_last_start  # (pfrate 11-30: a failing request is aborted alone, the serve loop goes on)
                try:
                    meta, ids_ = unpack_prefill_req(payload)
                    try:  # D's send time (D adds t_send_wall from 11-30): lag D send -> P reader
                        _arr = sender.arrival.get(rid)
                        SW.note_arrival_lag(rid, (_arr[0] - float(meta["t_send_wall"])) if _arr is not None and meta.get("t_send_wall") else None, log=lambda m_: print(m_, flush=True))
                    except Exception:  # noqa: BLE001
                        pass
                    n = int(meta["n"])
                    if _zend_saved[0] is not None:  # (end of a per-request tail override: back to the session's mode)
                        ZEND[0], _zend_saved[0] = _zend_saved[0], None
                    if ZCC[0] and ZEND[0] and meta.get("zc_tail") and not PREFIX:  # pfrate 11-30 (gate record sets): D asks for a TAIL-mode state (at the cap) in a no-tail session; only without the resident store (its entries are per mode)
                        _zend_saved[0], ZEND[0] = ZEND[0], False
                    align = int(meta.get("cap_align") or 0)
                    ids = np.asarray(ids_, dtype=np.int64)
                    end, cap, chunks = plan(n, align)
                    if (end < 512 and not (ZCC[0] and ZEND[0])) or end < 1 or chunks[-1][0] + chunk > MAXSEQ or chunks[-1][1] - chunks[-1][0] > chunk:  # (pfrate 11-30, user: every prefill on P: no-tail serves any N >= 1, one padded chunk)
                        # unservable here (too short / beyond max_seq): tell D instead of crashing the mesh process
                        reason = f"N={n} end={end} not servable (max_seq {MAXSEQ}, chunk {chunk})"
                        print(f"PQ SERVE ABORT rid={rid}: {reason}", flush=True)
                        sender.send(F.pack_json(F.T_ABORT, {"reason": reason, "request_id": rid}, rid))
                        continue
                    d_hit = int(meta.get("d_hit") or 0) // 32 * 32
                    d_hit = min(d_hit, cap)
                    # ---- P-resident prefix (ResidentStore): the slot whose stored ids are a prefix of this prompt (rows [0, cap_s) final, ring at cap_s) with cap_s <= last_start (bit-exact, resume_c [M]); else LRU slot, cold
                    dec = store.begin(ids, n, align)
                    _dec_ref[0] = dec
                    if dec is None:
                        reason = f"N={n}: no free resident slot"
                        print(f"PQ SERVE ABORT rid={rid}: {reason}", flush=True)
                        sender.send(F.pack_json(F.T_ABORT, {"reason": reason, "request_id": rid}, rid))
                        continue
                    slot, base, chunks = dec.slot, dec.base, dec.chunks
                    from pf_two_node import p_plan as PL

                    _hm_mode = os.environ.get("P_ZC_HALO_M", "1")  # 1 = the split (old), pin = the halo at m from P's own window pin during the NORMAL plan (pfrate 12-01, option d), else off
                    _hm_ok = bool(ZCC[0] and ZEND[0] and zc_cfg.get("halo_m") and not meta.get("no_halo_m"))
                    halo_on = _hm_ok and _hm_mode == "1"  # (P_ZC_HALO_M, no-tail only: compute to m = floor512(n), its halo for D's import of [0, m), then ONE cont chunk [m, n))
                    if dec.kind in ("resume", "cold", "ckpt", "cont"):  # (pfrate 11-30: one planner for every computing kind; a last chunk never starts after last_start except as a cont from the resident cap)
                        chunks, halo_m, bypass_lo = PL.plan_request(n, base, dec.kind, chunk, model.last_start, end=end, halo=halo_on, tailfit=(PLAN == "tailfit" and not meta.get("plan_classic")), max_seq=SLOT_CAPS[slot])
                    else:  # (xconv / same: the store's plan, checked the same way)
                        halo_m, bypass_lo = 0, set()
                        for lo_, hi_, last_ in chunks:
                            if last_ and lo_ > model.last_start(hi_):
                                raise ValueError(f"plan ({dec.kind}): last chunk [{lo_}, {hi_}) starts after last_start {model.last_start(hi_)}")
                    pin_m = 0
                    _s3_late = [None]  # (P_ZC_S3_DEFER=late: the S3 read-back of this request, run after the window sync)
                    if _hm_ok and _hm_mode == "pin" and n % 512 and n // 512 * 512 >= 512 and chunks:
                        m_ = n // 512 * 512  # (the window rows [m - 128, m) must be written by THIS request's exact last chunk: it starts at or below m - 128)
                        if base <= m_ - 128 and chunks[-1][2] and chunks[-1][0] <= m_ - 128 and chunks[-1][1] == n:
                            pin_m = m_
                            halo_m = m_  # (announced in REQ_BEGIN: D's assembler then requires the HALOM records)
                    mode_s = f"RESUME slot {slot} from base {base} (delta {cap-base})" if base else f"COLD slot {slot} ({dec.reason or 'no resident prefix'})"
                    ship_from = min(d_hit, cap)
                    if ZCC[0]:
                        pt_ = int(zc_cfg.get("page_tokens", 128))
                        ship_from = PL.ship_from(d_hit, cap, pt_, int(os.environ.get("P_ZC_SF_ALIGN", "512")))  # (pfkx 12-01 piece 2a: a delta's KEYCOL starts on a whole bfp8 tile row of D's slab; D's d_hit is 512-aligned in practice: then no change)
                    print(f"PQ SERVE rid={rid} {mode_s}; d_hit={d_hit} ship_from={ship_from}", flush=True)
                    tl[rid] = dict(n=n, cap=cap, chunks=len(chunks), resumed_from=base, ship_from=ship_from, resident_hit=bool(base), resume_kind=dec.kind, evicted=[k.hex() for k in dec.evicted], cold_lcp=list(dec.lcp))
                    first = [None]

                    def send(fr, first=first, rid=rid, sender=sender, tl=tl):
                        if rid in sender.aborted:  # (pfrate 12-01: D gave this request up: its frames would only eat D's credit window)
                            sender.dropped += 1
                            return
                        if first[0] is None and int.from_bytes(fr[6:8], "little") == F.T_REC:
                            first[0] = time.perf_counter()
                            tl[rid]["t_first_sent"] = first[0]
                        sender.send(fr)
                        tl[rid]["t_last_sent"] = time.perf_counter()

                    zn = (n if ZEND[0] else cap) if ZCC[0] else n  # P_ZC: the position of the shipped state (REQ_BEGIN "n" = what D's ZcAssembler completes)
                    s3on = bool(ZCC[0] and ZEND[0] and s3cap is not None) and live_int("s3_arm", 1) == 1  # (pfrate 12-01 A/B: live s3_arm=0 = hooks installed but never armed, the request ships no S3)
                    os.environ["P_ZC_S3_COPY"] = str(live_int("s3_copy", 1))  # (A/B: live s3_copy=0 = hooks armed but no device copies; the request ships no S3 records)
                    if ZCC[0]:
                        from pf_two_node.zc_emit import ZcExporter

                        ex = ZcExporter(rid, zn, ship_from, send, geom=zc_cfg)  # every layout parameter from D's HELLO_ACK (B=16 / B=32 entries differ)
                        last_served = None  # (the end-of-session re-read compares v1 records)
                        cur.update(ex=ex, cap=-(-zn // 32) * 32, slot=slot, ship_from=ship_from, zc=True)
                    else:
                        ex = Exporter(reader, slot, rid, cap, LBC, VALID, send, keep=(os.environ.get("P_KEEP") == "1"))
                        last_served = (ex, slot)
                        cur.update(ex=ex, cap=cap, slot=slot, ship_from=ship_from, zc=False)
                    jobs.put(("ctl", F.pack_json(F.T_REQ_BEGIN, {"request_id": rid, "n": zn, "prompt_n": n, "mode": "exact", "cap": cap, "chunk": chunk, "n_chunks": len(chunks), "window_valid_layers": VALID,
                                                               "expect_bytes": {"hist": (cap - ship_from) * 3040, "snap": 40 * 4 * 32768}, "ship_from": ship_from, "resumed_from": base, "resume_kind": dec.kind, "resumed_cap": dec.resumed_cap, "evicted": [k.hex() for k in dec.evicted], "p_commit": P_COMMIT, **({"halo_m": halo_m} if halo_m else {}), **({"zc": 1, "zc_end": "n" if ZEND[0] else "cap", "zc_s3": int(s3on), "cfgs": [5, 6, 7, 8] + ([9, 10, 11] if s3on else []), "page_k0": ship_from // int(zc_cfg.get("page_tokens", 128)), "pages": -(-zn // int(zc_cfg.get("page_tokens", 128))) - ship_from // int(zc_cfg.get("page_tokens", 128))} if ZCC[0] else {})}, rid)))
                    t_prep = time.perf_counter()
                    pre_in = [C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp)) for lo, hi, _l in chunks] if PREUP else None
                    tl[rid]["prep_s"] = time.perf_counter() - t_prep
                    ttnn.synchronize_device(mesh_device)
                    tl[rid]["t_start"] = time.perf_counter()
                    tl[rid]["chunk_disp"] = []
                    tl[rid]["chunk_done"] = []
                    st_ = runtime.state(*KV(slot))
                    _pin_saved = None
                    if pin_m:
                        from pf_two_node import halo_pin as HP

                        _pin_saved = HP.arm([st_.window[l_] for l_ in range(40)], pin_m)
                        if _pin_saved is None:
                            raise RuntimeError("P_ZC_HALO_M=pin: a window cache has no pin (WINDOW_KV_KEEP must be snapshot128)")
                    if dec.kind in ("xconv", "move"):  # another conversation's shared prefix (xconv, the donor stays resident) or this conversation's own outgrown small slot (move, freed at commit): device-to-device copy of the donor's served rows [0, base) (byte-exact, pf_two_node/slab_copy.py)
                        from pf_two_node.slab_copy import bump_versions, copy_prefix_kv

                        copy_prefix_kv(*KV(dec.donor_slot), *KV(slot), base, chunk)
                        if os.environ.get("P_MOVE_VERIFY") == "1":  # (pfrate 12-01 device check of the cross-allocation copy: history rows [0, base) of the KV source layers read back from BOTH slots must be byte-equal)
                            ttnn.synchronize_device(mesh_device)
                            b32_ = base // 32 * 32
                            bad_ = []
                            for L_ in (2, 8, 14, 20):
                                h1_ = trs[dec.donor_slot].start_layer(L_, 0, b32_, LBC, chunk, False)
                                h2_ = trs[slot].start_layer(L_, 0, b32_, LBC, chunk, False)
                                ttnn.synchronize_device(mesh_device)
                                p1_, p2_ = trs[dec.donor_slot].finalize(h1_, chunk), trs[slot].finalize(h2_, chunk)
                                for k__ in set(p1_) | set(p2_):
                                    if bytes(p1_.get(k__, b"")) != bytes(p2_.get(k__, b"")):
                                        bad_.append((L_, k__))
                            print(f"PQ MOVE_VERIFY rid={rid} {dec.kind} slot {dec.donor_slot} -> {slot} base {base}: {'BYTE-EQUAL' if not bad_ else 'DIFFER ' + str(bad_[:6])}", flush=True)
                        bump_versions(st_)
                        ttnn.synchronize_device(mesh_device)
                    if base > ship_from:
                        catch_up(ex, ship_from, base, rid)  # rows kept in the slot, shipped now (D does not hold them)
                    ckpt_new = None
                    ckpt_at = None
                    extra_ck = {}
                    if dec.kind in ("ckpt", "xconv", "move"):  # restart at the stored ring checkpoint: layers 0-19 window rows [base-128, base) + the slot's ids (Engram tails)
                        for l_ in range(20):
                            st_.window[l_].load_ring(dec.load_ckpt[l_], base)
                        st_.load_tokens(torch.tensor(ids[:base], dtype=torch.int64))
                    if dec.kind == "same" and not ZCC[0]:  # nothing to compute: the slot already holds rows [0, cap) and the ring at cap; read the snapshots (+ kept rows above) out of it
                        after_chunk(ex, cap, cap, True, rid, True)
                    orig_check = model._check_last_start
                    if dec.kind == "cont":  # continue from the resident cap with the decoder ON (the decoder rings at cap are valid, T2): the floor check is for a masked carry
                        model._check_last_start = lambda *a_, **k_: None
                    grid_cur = live_int("grid_max", CKPT_GRID_MAX)
                    store.grid_max = grid_cur
                    for k_, (lo, hi, last) in enumerate(chunks):
                        t_c = time.perf_counter()
                        final = k_ == len(chunks) - 1  # (P_ZC_HALO_M: two 'last' chunks; S3 and the request's end belong to the final one)
                        if lo in bypass_lo:  # (cont semantics: continues the slot's exact state at lo with the decoder on, P's 'cont', device-validated)
                            model._check_last_start = lambda *a_, **k_: None
                        if grid_cur and not last and 0 < lo <= grid_cur and lo % chunk == 0:  # grid checkpoint (shared system prefix)
                            ck_ = store.find_ckpt(ids, lo) if live_int("grid_reuse", int(GRID_REUSE)) else None  # P_GRID_REUSE=1: another resident entry with the same ids[:lo] already holds this ring: no device sync, no reads
                            if ck_ is not None:
                                extra_ck[lo] = ck_
                                grid_reused[0] += 1
                            else:
                                ttnn.synchronize_device(mesh_device)
                                extra_ck[lo] = {l_: st_.window[l_].ring_host(lo).float().clone() for l_ in range(20)}
                                grid_read[0] += 1
                                if CKPT_VERIFY and ck_verified[0] < CKPT_VERIFY and os.environ.get("P_CKPT_FAST") in ("0", "1") and live_int("ckpt_fast", int(os.environ.get("P_CKPT_FAST", "0"))):  # P_CKPT_VERIFY=K: the first K grid checkpoints are read again the original (eager, all chips) way and compared
                                    from pf_two_node import ckpt_fast as _cf

                                    ck_verified[0] += 1
                                    _cf.FORCE_EAGER[0] = True
                                    try:
                                        ref_ck = {l_: st_.window[l_].ring_host(lo).float().clone() for l_ in range(20)}
                                    finally:
                                        _cf.FORCE_EAGER[0] = False
                                    bad_ck = [l_ for l_ in range(20) if not torch.equal(ref_ck[l_], extra_ck[lo][l_])]
                                    print(f"PQ CKPT_VERIFY lo={lo}: lazy vs eager ring checkpoints differ in layers {bad_ck}", flush=True)
                                    if bad_ck:  # never crash the server: use the eager rings and stay eager from now on
                                        print(f"PQ CKPT_VERIFY MISMATCH: P_CKPT_FAST disabled for the rest of the run (layers {bad_ck})", flush=True)
                                        extra_ck[lo] = ref_ck
                                        _cf.DISABLED[0] = True
                        if last and SMALL in ("ckpt", "both") and live_int("tail_ckpt", 1):  # ring checkpoint of layers 0-19 at the last chunk's start (host, 2.5 MiB): the next small-delta turn restarts here
                            ttnn.synchronize_device(mesh_device)
                            ckpt_new, ckpt_at = {l_: st_.window[l_].ring_host(lo).float().clone() for l_ in range(20)}, lo
                        inp = pre_in[k_] if PREUP else C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
                        if s3on and last:  # (the split request [.., m) + [m, n): both chunks may hold positions of the tap window [n - 128, n))
                            s3cap.arm(n, lo, chunk, keep=not (k_ == 0 or not chunks[k_ - 1][2]))
                        if tracer is None or not tracer.handle(inp, kv, slot, lo, hi, last, lo, req_ids=ids):
                            runtime.prefill_chunk(inp, KV(slot)[0], slot_id=KV(slot)[1], actual_start=lo, actual_end=hi, request_id=rid, last=last, global_write_start=lo, req_ids=ids)
                        if s3on and last and final:
                            def _s3_take(rid=rid, n=n, slot=slot, base=base, dec=dec):
                                _t_s3 = time.perf_counter()
                                res_ = s3cap.take()
                                tl[rid]["s3_prof"] = res_.pop("prof", None)  # (P_ZC_S3_PROF: host ms of the armed hooks, REQ_END "s3_prof")
                                lay_ = res_.pop("layers", None)
                                if lay_ and os.environ.get("P_ZC_LAYER_DUMP"):  # (pfrate 12-01: per-layer input streams at n-1 + the head input, fp32 [4, H] each)
                                    os.makedirs(os.environ["P_ZC_LAYER_DUMP"], exist_ok=True)
                                    hx_ = res_.get("headin")
                                    np.savez(os.path.join(os.environ["P_ZC_LAYER_DUMP"], f"layers_{rid}.npz"), **{f"L{k}": v.float().numpy() for k, v in lay_.items()}, **({"head_x": hx_[0].float().numpy(), "head_pres": hx_[1].float().numpy()} if hx_ else {}))
                                from pf_two_node.zc_s3 import merge_taps

                                prev_ = s3_tapbuf.get(slot) if dec.kind in ("cont", "resume", "ckpt") else None  # (the slot's previous window: same conversation up to base)
                                taps_ = merge_taps(res_, n, prev_, prev_below=base)
                                if taps_ is not None:
                                    res_["taps"] = taps_
                                    s3_tapbuf[slot] = (n, taps_)
                                else:
                                    res_.pop("taps", None)
                                    print(f"PQ ZC S3: tap window [{n - 128}, {n}) not complete for rid={rid} (base {base}): no S3 records", flush=True)
                                s3_resident[slot] = (n, res_)
                                tl[rid]["s3_s"] = round(time.perf_counter() - _t_s3, 4)
                            if S3_LATE:  # (P_ZC_S3_DEFER=late: read the copies after the window sync below, which waits for the device anyway)
                                _s3_late[0] = _s3_take
                            else:
                                _s3_take()
                        ttnn.deallocate(inp)
                        if ACK == "nosync":
                            after_chunk(ex, lo, hi, last, rid, last and final)
                        if halo_m and hi == halo_m and not meta.get("split_nocap"):  # the state is exactly at m: its halo for D's import (the ring holds [m - 192, m)); control 'split_nocap': no read at m
                            t_h0 = time.perf_counter()
                            ttnn.synchronize_device(mesh_device)
                            rings_m = {l_: st_.window[l_].ring_host(halo_m).to(torch.bfloat16) for l_ in range(40)}
                            jobs.put(("zchalom", ex, rings_m, halo_m))
                            tl[rid]["halo_m_s"] = round(time.perf_counter() - t_h0, 4)
                        tl[rid]["chunk_disp"].append(time.perf_counter() - t_c)
                    model._check_last_start = orig_check
                    tl[rid]["t_dispatch_end"] = time.perf_counter()
                    if ACK != "nosync":
                        ttnn.synchronize_device(mesh_device)
                        flush_pending(jobs)
                        tl[rid]["t_pf_end"] = time.perf_counter()
                    if ZCC[0]:  # window state at zn (n, or the cap in tail mode) of all 40 layers (ring_host: P_CKPT_FAST reads only the owning chips) -> HALO + RING records on the worker
                        t_w0 = time.perf_counter()
                        ttnn.synchronize_device(mesh_device)
                        rings_ = {l_: st_.window[l_].ring_host(zn).to(torch.bfloat16) for l_ in range(40)}
                        tl[rid]["zc_window_s"] = time.perf_counter() - t_w0
                        if _s3_late[0] is not None:
                            _s3_late[0]()
                            _s3_late[0] = None
                        jobs.put(("zcwin", ex, rings_))
                        if pin_m:  # the halo at m from the pins (same computation as the resident state; no grid change)
                            t_h0 = time.perf_counter()
                            rings_m = HP.take([st_.window[l_] for l_ in range(40)], pin_m, _pin_saved)
                            _pin_saved = None
                            if rings_m is None:
                                raise RuntimeError(f"P_ZC_HALO_M=pin: the pins do not hold [{pin_m - 128}, {pin_m}) after the request")
                            jobs.put(("zchalom", ex, rings_m, pin_m))
                            tl[rid]["halo_m_s"] = round(time.perf_counter() - t_h0, 4)
                        if s3on and s3_resident.get(slot, (None,))[0] == n:  # computed now, or kept from the request that computed this slot to n ('same')
                            jobs.put(("zcs3", ex, s3_resident[slot][1]))
                    tl[rid]["t_end_enq"] = time.perf_counter()  # (pfrate 12-01 cost breakdown: how long the end waits in the export lane)
                    jobs.put(("end", ex, rid))
                    store.commit(dec, ids, ckpt=ckpt_new, ckpt_pos=ckpt_at, extra=extra_ck or None)
                except Exception as e_req:  # noqa: BLE001
                    import traceback as _tb

                    model._check_last_start = _orig_check_req
                    try:  # (a request that failed with its pins armed: give the pins back their default)
                        if locals().get("_pin_saved"):
                            for c_, s_ in zip([st_.window[l_] for l_ in range(40)], _pin_saved):
                                c_.pin_at = s_
                                c_.pin.reset()
                    except Exception:  # noqa: BLE001
                        pass
                    print(f"PQ SERVE REQUEST ERROR rid={rid}: {e_req!r} -> ABORT to D, serving continues\n{_tb.format_exc()}", flush=True)
                    if _dec_ref[0] is not None:
                        store.abort(_dec_ref[0])  # (the slot's contents are undefined now)
                        s3_resident.pop(_dec_ref[0].slot, None)
                        s3_tapbuf.pop(_dec_ref[0].slot, None)
                    try:
                        ttnn.synchronize_device(mesh_device)
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        sender.send(F.pack_json(F.T_ABORT, {"reason": f"P error: {e_req!r}"[:400], "request_id": rid}, rid))
                    except Exception:  # noqa: BLE001 - the session is gone: the loop reconnects
                        pass
                    t_idle = time.time()
                    continue
                served += 1
                t_idle = time.time()
                v = tl[rid]
                print(f"PQ SERVE rid={rid} N={n} end={end} cap={cap} chunks={len(chunks)} start={v['t_start']-t0s:.3f} compute {v.get('t_pf_end', time.perf_counter())-v['t_start']:.3f} s so far; (D answers asynchronously)", flush=True)
                if tracer is not None:
                    print(f"PQ TRACE stats {tracer.stats} traces {len(tracer.traces)}", flush=True)
                print(f"PQ GRIDCKPT cumulative: reused {grid_reused[0]} read {grid_read[0]} (P_GRID_REUSE={int(live_int('grid_reuse', int(GRID_REUSE)))}, P_CKPT_FAST={int(live_int('ckpt_fast', int(os.environ.get('P_CKPT_FAST', '0') == '1')))})", flush=True)
                if served % 4 == 1:
                    dram(f"after request {served} (working set: export slices etc.)")
                for r_, v_ in list(tl.items()):
                    if r_ in sender.done and "reported" not in v_:
                        v_["reported"] = True
                        v_["t_done"] = sender.done[r_][0]
                        print(f"PQ SERVE DONE rid={r_} ok={sender.done[r_][1]==F.T_REQ_DONE} first_rec_sent_after_start={v_.get('t_first_sent',0)-v_['t_start']:.3f} pf_end->done {v_['t_done']-v_.get('t_pf_end', v_['t_done']):.3f} s start->done {v_['t_done']-v_['t_start']:.3f} s", flush=True)
            # end of session: let D's last answers arrive, report, tear down
            time.sleep(2)
            for r_, v_ in tl.items():
                if "reported" not in v_ and r_ in sender.done:
                    print(f"PQ SERVE DONE rid={r_} ok={sender.done[r_][1]==F.T_REQ_DONE} pf_end->done {sender.done[r_][0]-v_.get('t_pf_end', sender.done[r_][0]):.3f} s start->done {sender.done[r_][0]-v_['t_start']:.3f} s", flush=True)
            jobs.put(None)
            wth.join(timeout=120)
            sender.close()
            drain_done()
        print("PQ SERVE END", flush=True)
        if last_served is not None:
            ex, slot = last_served
            bad = mism = nrec = 0
            for (cfg, layer), data in sorted(ex.data.items()):
                rb = F.CFG[cfg][3]
                poss = range(0, 128, 32) if cfg == 0 else range(0, ex.cap, 32)
                for i, p in enumerate(poss):
                    raw, n_m, _ = reader.record(cfg, slot, layer, p, all_chips=True)
                    nrec += 1
                    mism += n_m
                    bad += raw != bytes(data[i * rb : (i + 1) * rb])
            print(f"PQ SERVE re-read of the last served request rid={ex.rid} (all chips): {nrec} records, differ {bad}, replica mismatches {mism}", flush=True)
