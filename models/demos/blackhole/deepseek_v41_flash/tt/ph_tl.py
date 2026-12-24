# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_PH_TL=1 (instrumentation only, default off): the host timeline of every served P call (pone_driver.prefill_forward).

Wraps the methods a P call runs through (driver, APC backend, wire backend, P runtime, trace set, tail) and keeps per call, relative to
the call's start: every wrapped span (name, depth, start / end ms, device program ids issued inside it), every ``execute_trace`` (ms,
trace id) and, with ``DSV41_PH_TL_EV=1``, the DEVICE completion time of the work enqueued before chosen points: an event is recorded
there and a side thread waits on each event in order (``event_synchronize`` spins on the completion counter with the GIL released) and
stamps the return. A replay's device start is then max(its enqueue, the completion of the event recorded right before it): the device
idle in front of P's work is measured, not inferred. The side thread spins a core: measurement runs only.

Per P chunk of the call (sizes fork, DSV41_RFP2_FINAL_SIZES A/B): "win" = [{lo, hi, size, final, traced, replays, why}]: the chunk's
size (5120 / 3072 / 1024), whether its body replayed a trace (traced; a final's +fin replay counts in replays: 2 for a traced final with
its finish trace) and the eager reasons it added (P runtime's ptrace_why delta, every size's lane included).

One JSON line per call to ``DSV41_PH_TL_FILE`` (default: the log). Nothing here changes what the device computes: event records are
queue markers (not inside a trace capture: skipped while P or rel7 captures).
"""

import functools
import json
import os
import queue
import sys
import threading
import time

ON = os.environ.get("DSV41_PH_TL", "0") == "1"
EV = ON and os.environ.get("DSV41_PH_TL_EV", "0") == "1"
FILE = os.environ.get("DSV41_PH_TL_FILE", "")
pc = time.perf_counter

_C = {"cur": None, "n": 0, "depth": 0, "fh": None, "installed": False, "log": print, "armed": False}
_EVQ = queue.Queue()


def _opid():
    try:
        import ttnn

        return int(ttnn._ttnn.get_device_operation_id())
    except Exception:  # noqa: BLE001
        return -1


def _capturing():
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

        if PTS.CAPTURING[0]:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _ev_thread():
    import ttnn

    while True:
        key, ev = _EVQ.get()
        try:
            ttnn.event_synchronize(ev)
        except Exception:  # noqa: BLE001
            pass
        t = pc()
        _out(json.dumps({"ev": [key[0], key[1], round(t, 6)]}))


def ev(name):
    """an event at this point of the current call (DSV41_PH_TL_EV): its device completion is stamped by the side thread"""
    c = _C["cur"]
    if c is None or not c.get("ev_on") or _capturing():
        return
    import ttnn

    md = c.get("md")
    if md is None:
        return
    t = pc()
    e = ttnn.record_event(md, 0)
    k = (c["no"], len(c["ev"]))
    c["ev"].append([name, round(1e3 * (t - c["t0"]), 3)])
    _EVQ.put((k, e))


def _span(name, f):
    @functools.wraps(f)
    def w(*a, **k):
        c = _C["cur"]
        if c is None:
            return f(*a, **k)
        d = _C["depth"]
        _C["depth"] = d + 1
        t0, o0 = pc(), _opid()
        try:
            return f(*a, **k)
        finally:
            _C["depth"] = d
            c["sp"].append((name, d, round(1e3 * (t0 - c["t0"]), 3), round(1e3 * (pc() - c["t0"]), 3), o0, _opid()))
            if name in _EV_AFTER:
                ev(f"/{name}")

    w._ph_tl = True
    return w


# spans after which an event is recorded (EV): the device's progress at the end of each part of the call
_EV_AFTER = {
    "A.begin",
    "A.restore",
    "W.store_chunk",
    "W.input",
    "M.begin_chunk",
    "W.carries",
    "W.fin",
    "W.final",
    "A.commit",
    "W.chunk",
}


_MISSING = []


def _wrap_windows(PW):
    """PoneBackend.chunk records each chunk of the current call (its size, final, traced or eager: the P trace set's replay count and the
    runtime's eager reasons across the call), under the generic span ("W.chunk") wrapped on top of it"""
    f = PW.PoneBackend.chunk
    if getattr(f, "_ph_tl_win", False) or getattr(f, "_ph_tl", False):
        return

    @functools.wraps(f)
    def w(be, user, tokens, lo, hi, size, final, vis, want_logits):
        c = _C["cur"]
        if c is None:
            return f(be, user, tokens, lo, hi, size, final, vis, want_logits)
        rt = getattr(getattr(be, "p", None), "runtime", None)
        ts = getattr(rt, "ptraces", None)
        r0 = int((getattr(ts, "stats", None) or {}).get("replayed", 0))
        why0 = _why_rt(rt)
        try:
            return f(be, user, tokens, lo, hi, size, final, vis, want_logits)
        finally:
            r1 = int((getattr(ts, "stats", None) or {}).get("replayed", 0))
            why1 = _why_rt(rt)
            c["win"].append(
                dict(lo=int(lo), hi=int(hi), size=int(size), final=bool(final), traced=r1 > r0, replays=r1 - r0,
                     why={k: v - why0.get(k, 0) for k, v in why1.items() if v != why0.get(k, 0)})  # fmt: skip
            )

    w._ph_tl_win = True
    PW.PoneBackend.chunk = w


def _wrap(obj, attr, name):
    f = getattr(obj, attr, None)
    if f is None:
        _MISSING.append(f"{getattr(obj, '__name__', obj)}.{attr}")
        return
    if getattr(f, "_ph_tl", False):
        return
    setattr(obj, attr, _span(name, f))


def install(log=print):
    """wrap the P call's methods (idempotent). Called from pone_driver.build when DSV41_PH_TL=1."""
    if not ON or _C["installed"]:
        return
    _C["installed"], _C["log"] = True, log
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW
    from models.demos.deepseek_v41_flash_d_p.tt import model as PM
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as RA

    for attr, nm in (("place", "D.place"),):
        _wrap(PD, attr, nm)
    _wrap(PD.PPrefill, "run", "D.run")
    for attr, nm in (
        ("begin", "A.begin"),
        ("_restore", "A.restore"),
        ("_one", "A.one"),
        ("first", "A.first"),
        ("_rebind", "A.rebind"),
    ):
        _wrap(PA.ApcBackend, attr, nm)
    for attr, nm in (
        ("begin", "apc.bind"),
        ("restore_keys", "apc.keys"),
        ("restore_carry", "apc.carry"),
        ("restore_host", "apc.host"),
        ("tap_at", "apc.tap"),
        ("commit", "A.commit"),
        ("restored_done", "apc.done"),
    ):
        _wrap(PA.PoneApc, attr, nm)
    _wrap_windows(PW)
    for attr, nm in (
        ("begin", "W.begin"),
        ("_bind_store", "W.bind"),
        ("chunk", "W.chunk"),
        ("_input", "W.input"),
        ("_engram", "W.engram"),
        ("_prepack_next", "W.prepack"),
        ("epre_first", "W.epre"),
        ("_final", "W.final"),
        ("carries", "W.carries"),
        ("_tail_finish", "W.fin"),
        ("seed_history", "W.seed"),
        ("put_carry", "W.put_carry"),
        ("carry_restored", "W.carry_restored"),
        ("halo_rows", "W.halo_rows"),
        ("tap_arm", "W.tap_arm"),
        ("first", "W.first"),
        ("_unpark", "W.unpark"),
    ):
        _wrap(PW.PoneBackend, attr, nm)
    try:
        from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

        _wrap(PS.PagedPStore, "chunk", "W.store_chunk")
        _wrap(PS.PagedPStore, "finish", "W.store_finish")
    except Exception:  # noqa: BLE001
        pass
    for attr, nm in (("prefill_chunk", "R.chunk"), ("_ptrace_chunk", "R.trace")):
        _wrap(RA.DS41PrefillRuntime, attr, nm)
    f_key = RA.DS41PrefillRuntime._ptrace_key
    if not getattr(f_key, "_ph_tl", False):

        def key_w(rt, *a, **k):
            c = _C["cur"]
            if c is None:
                return f_key(rt, *a, **k)
            t0 = pc()
            key = f_key(rt, *a, **k)
            ts = getattr(rt, "ptraces", None)
            c["sp"].append(
                ("R.key", _C["depth"], round(1e3 * (t0 - c["t0"]), 3), round(1e3 * (pc() - c["t0"]), 3), -1, -1)
            )
            c["keys"].append([str(key), bool(key is not None and ts is not None and key in ts.traces)])
            return key

        key_w._ph_tl = True
        RA.DS41PrefillRuntime._ptrace_key = key_w
    for attr, nm in (
        ("begin_chunk", "M.begin_chunk"),
        ("wait_engram", "M.wait_engram"),
        ("embed", "M.embed"),
        ("layer", "M.layer"),
    ):
        _wrap(PM.TtDS41Model, attr, nm)
    _wrap(PTS.PTraceSet, "run", "TS.run")
    _wrap(PT.PTail, "finish", "T.finish")
    _wrap(PT.PTail, "finish_host", "T.finish_host")
    _wrap(PT.PendingFirst, "result", "T.result")
    orig = ttnn.execute_trace

    def xt(md, tid, *a, **k):
        c = _C["cur"]
        if c is not None:
            ev(f"pre_xt{int(tid)}")
            t = pc()
            out = orig(md, tid, *a, **k)
            c["xt"].append((int(tid), round(1e3 * (t - c["t0"]), 3), round(1e3 * (pc() - c["t0"]), 3), _opid()))
            ev(f"xt{int(tid)}")
            return out
        return orig(md, tid, *a, **k)

    ttnn.execute_trace = xt
    if FILE:
        _C["fh"] = open(FILE, "a", buffering=1)
    if EV:
        threading.Thread(target=_ev_thread, name="ph_tl_ev", daemon=True).start()
    _C["si0"] = sys.getswitchinterval()
    log(f"DSV4.1 ph_tl installed (ev {EV}, file {FILE or 'log'}; not found: {_MISSING})")


_WLOCK = threading.Lock()


def _rt(gen):
    try:
        be = gen.pp.backend
        return getattr(be, "inner", be).p.runtime
    except Exception:  # noqa: BLE001
        return None


def _why(gen):
    return _why_rt(_rt(gen))


def _why_rt(rt):
    d = dict(getattr(rt, "ptrace_why", {}) or {}) if rt is not None else {}
    lanes = getattr(rt, "_lanes", {}) or {}
    for c, lane in lanes.items():  # (the 1024 lane's runtime members, its own why counts)
        w = lane.get("ptrace_why") if isinstance(lane, dict) else None
        for k, v in (w or {}).items():
            d[f"{c}:{k}"] = v
    return d


def _store_rb(gen):
    """the P store's rebuild call stats (PONE_STORE_REBUILD_CALL_STATS=1: rb_n_<kind> / rb_ms_<kind>), {} without them"""
    try:
        be = gen.pp.backend
        st = getattr(be, "inner", be).store.stats
        return {k: v for k, v in st.items() if str(k).startswith("rb_")}
    except Exception:  # noqa: BLE001
        return {}


def _frozen(gen):
    try:
        be = gen.pp.backend
        be = getattr(be, "inner", be)
        ts = be.p.runtime.ptraces
        return ts is None or bool(getattr(ts, "frozen", True))
    except Exception:  # noqa: BLE001
        return True


def call_begin(gen):
    """the start of a served P call (pone_driver._prefill_forward); armed once P's traces are frozen (no capture can follow)"""
    if not ON or not _C["installed"]:
        return
    if not _C["armed"]:
        _C["armed"] = _frozen(gen)
        if not _C["armed"]:
            return
    _C["n"] += 1
    _C["depth"] = 0
    md = getattr(getattr(gen, "m", None), "md", None)
    from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF

    ev_on = EV and PF.on("DSV41_PH_TL_EV")
    if ev_on:
        # (the side thread's stamp needs the GIL back: a short switch interval keeps that within ~0.1 ms of the device event; the
        # interval goes back at the call's end)
        sys.setswitchinterval(float(os.environ.get("DSV41_PH_TL_SWITCH", "0.0001")))
    if _C["n"] == 1:
        rt = _rt(gen)
        ts = getattr(rt, "ptraces", None)
        if ts is not None:  # (once: every P trace's id -> key, for the replay counts per key)
            _out(json.dumps({"tids": {str(int(r.tid)): str(k) for k, r in ts.traces.items()}}, separators=(",", ":")))
    _C["cur"] = dict(
        no=_C["n"],
        t0=pc(),
        wall=time.time(),
        sp=[],
        xt=[],
        ev=[],
        md=md,
        op0=_opid(),
        why=_why(gen),
        rb=_store_rb(gen),  # (call_end's rb delta reads it)
        ev_on=ev_on,
        keys=[],
        win=[],
    )
    ev("call0")


def call_end(gen, info=None):
    """the end of the call: one JSON line. Event completions are written by the side thread as their own lines
    ({"ev": [call no, event no, perf_counter]}), joined offline by call no (t0 is in the call line): a non-final call returns long
    before its device work completes."""
    c = _C["cur"]
    if c is None:
        return
    _C["cur"] = None
    t1 = pc()
    if c.get("ev_on"):
        sys.setswitchinterval(_C.get("si0", 0.005))
    rec = dict(no=c["no"], t0=round(c["t0"], 6), wall=round(c["wall"], 3), ms=round(1e3 * (t1 - c["t0"]), 3), op0=c["op0"], ops=_opid() - c["op0"],
               sp=c["sp"], xt=c["xt"], evq=c["ev"], ev_on=bool(c.get("ev_on")), keys=c["keys"], win=c["win"])  # fmt: skip
    rt = _rt(gen)
    if (
        rt is not None
    ):  # (each size's model: its last chunk's engram job times per layer, ms: hash / lookup / pack / upload / total / wait)
        et = {}
        models = [(int(getattr(getattr(rt, "config", None), "chunk_size", 0) or 0), getattr(rt, "model", None))]
        for cs_, lane in (getattr(rt, "_lanes", {}) or {}).items():
            if isinstance(lane, dict):
                models.append((int(cs_), lane.get("model")))
        for cs_, m in models:
            t = getattr(m, "engram_times", None)
            if t:
                et[str(cs_)] = {str(k): {a: round(float(b), 2) for a, b in v.items()} for k, v in t.items()}
                if c["no"] > 1:
                    t.clear()  # (only this call's jobs next time)
        if et:
            rec_et = et
        else:
            rec_et = None
    else:
        rec_et = None
    w1 = _why(gen)
    rec["why"] = {k: v - c["why"].get(k, 0) for k, v in w1.items() if v != c["why"].get(k, 0)}
    if rec_et:
        rec["engram"] = rec_et
    rb1 = _store_rb(gen)
    rb0 = c.get("rb") or {}
    rb = {k: round(v - rb0.get(k, 0), 3) for k, v in rb1.items() if v != rb0.get(k, 0)}
    if rb:
        rec["rb"] = rb
    if info:
        rec.update(info)
    _out(json.dumps(rec, separators=(",", ":")))


def _out(line):
    if _C["fh"] is not None:
        with _WLOCK:
            _C["fh"].write(line + "\n")
    else:
        _C["log"](f"DSV4.1 ph_tl {line}")
