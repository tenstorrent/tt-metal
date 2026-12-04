# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_TRACE_ALLOC_LOG=1 (with TT_METAL_TRACE_ALLOC_TRACKING=1, optionally TT_METAL_TRACE_ALLOC_TRACEBACKS=1): the ttnn trace-allocation tracker RAISES at the first ``execute_trace`` that finds a
buffer allocated after the trace's capture and still alive ("will be corrupted on replay"). This turns the raise into a log line (once per distinct buffer set): the trace id, the number of buffers,
and a count per allocating op (+ the model frame when tracebacks are on), then lets the replay go on.

Two switches for served measurement runs (sched 12-04, g4f2: the per-replay cost of the tracker; both default off):
  DSV41_TRACE_ALLOC_NOGC=1       ttnn's verify_before_replay runs a full gc.collect() and builds a referrer report BEFORE EVERY REPLAY of a trace that has a
                                 live post-capture buffer (g4f2: 18 such traces, decode traces among them -> seconds per bind, ITL p99 ~1 s). With this switch
                                 the check is one C++ query (get_unsafe_tracked_ids): the first occurrence of each buffer set is logged in the same format,
                                 nothing is collected, nothing raises (a buffer that only gc would have freed is reported: logging, not a gate on its own).
  DSV41_TRACE_ALLOC_OFF_FILE=P   when the file P exists, every later replay skips the check (latched: the launcher touches it after trackgate, so the
                                 AgentX window runs without per-replay checks; the C++ allocation accounting stays on: it is set at process start).
  DSV41_TRACE_ALLOC_EXEMPT=store (sched 12-04, coordinator's rel8 gate rule; default off): a flagged buffer whose id is in store's rebuild-trace kept-buffer
                                 registry (p_views.rebuild_trace_kept(): the 4 outputs a store rebuild capture keeps, consumed inside their own replay [C store])
                                 is NOT counted: it is logged on its own 'TRACE-ALLOC-EXEMPT trace <tid>: N ...' line (once per distinct set); every other
                                 buffer is reported as before. No registry (an older tree) or entries without "uid": nothing is exempt (said once)."""

import os
import re
import sys
from collections import Counter

_SEEN = set()
_EXEMPT_SAID = [False]


def store_kept_uids():
    """-> (the buffer ids of store's rebuild-trace kept buffers, the store traces' keys) from p_views.rebuild_trace_kept() ({"MeshTraceId(N)": [entry with
    "uid", ...]}, live store rebuild traces only); empty without it"""
    try:
        from models.demos.blackhole.deepseek_v41_flash.tt import p_views

        f = getattr(p_views, "rebuild_trace_kept", None)
        reg = f() if callable(f) else {}
    except Exception:  # noqa: BLE001 (no store / an older tree: nothing exempt)
        reg = {}
    uids, n = set(), 0
    for es in (reg or {}).values():
        for e in es or ():
            n += 1
            if isinstance(e, dict) and e.get("uid") is not None:
                uids.add(int(e["uid"]))
    if n and not uids and not _EXEMPT_SAID[0]:
        _EXEMPT_SAID[0] = True
        print(f"TRACE-ALLOC-EXEMPT: store's registry has {n} entries but no 'uid': nothing is exempt", flush=True)
    return uids, {str(k) for k in (reg or {})}


def _exempt(trace_id, ids, reg):
    """(store 12-04: a block is exempt iff the trace it is flagged at is a store rebuild trace in the registry AND its buffer is a registry entry)
    log the exempt ids once per (trace, set); -> the ids that still count"""
    uids, traces = reg
    if str(trace_id) not in traces:
        return list(ids)
    ex = tuple(sorted(int(b) for b in ids if int(b) in uids))
    if ex:
        k = ("exempt", trace_id if isinstance(trace_id, int) else str(trace_id), ex)
        if k not in _SEEN:
            _SEEN.add(k)
            print(
                f"TRACE-ALLOC-EXEMPT trace {trace_id}: {len(ex)} store rebuild-trace kept buffer(s) (registry), not counted",
                flush=True,
            )
    return [b for b in ids if int(b) not in ex]


def install():
    if os.environ.get("DSV41_TRACE_ALLOC_LOG") != "1":
        return
    try:
        from ttnn.tools import trace_allocation_tracker as T
    except Exception as e:  # noqa: BLE001
        print(f"TRACE-ALLOC-DIAG: tracker not importable: {e!r}", flush=True)
        return
    cls = T.TraceAllocationTracker
    if getattr(cls, "_dsv41_diag", False):
        return
    orig = cls.verify_before_replay
    nogc = os.environ.get("DSV41_TRACE_ALLOC_NOGC") == "1"
    off_file = os.environ.get("DSV41_TRACE_ALLOC_OFF_FILE") or None
    state = {"off": False, "calls": 0}
    query = getattr(T, "get_unsafe_tracked_ids", None)
    exempt = os.environ.get("DSV41_TRACE_ALLOC_EXEMPT") == "store"

    def verify(mesh_device, trace_id):
        if off_file is not None and not state["off"]:
            state["calls"] += 1
            if state["calls"] % 16 == 1 and os.path.exists(off_file):
                state["off"] = True
                print(f"TRACE-ALLOC-DIAG off: {off_file} exists, replays are no longer checked", flush=True)
        if state["off"]:
            return None
        if nogc and query is not None:
            live = query(mesh_device, trace_id)
            if not live:
                return None
            if exempt:
                keep = set(_exempt(trace_id, list(live), store_kept_uids()))
                live = {b: c for b, c in live.items() if b in keep}
                if not live:
                    return None
            ids = tuple(sorted(int(b) for b in live))
            key = (trace_id if isinstance(trace_id, int) else id(trace_id), ids)
            if key in _SEEN:
                return None
            _SEEN.add(key)
            ops = Counter(
                str(ctx or "?").splitlines()[0][:60] if str(ctx or "?").strip() else "?" for ctx in live.values()
            )
            print(
                f"TRACE-ALLOC-DIAG trace {trace_id}: {len(ids)} buffers alive before replay (allocated after its capture)",
                file=sys.stdout,
                flush=True,
            )
            for k, v in ops.most_common():
                print(f"TRACE-ALLOC-DIAG   x{v} {k}", flush=True)
            return None
        try:
            return orig(mesh_device, trace_id)
        except RuntimeError as e:
            msg = str(e)
            if "still alive before trace replay" not in msg:
                raise
            ids = tuple(sorted(re.findall(r"^Buffer (\d+)", msg, re.M)))
            reg = store_kept_uids() if exempt else (set(), set())
            n0 = len(ids)
            ids = tuple(sorted(str(b) for b in _exempt(trace_id, [int(b) for b in ids], reg)))
            uids = set(reg[0]) if len(ids) < n0 else set()  # (only this trace's exempt buffers are skipped below)
            if not ids:
                return None
            key = (trace_id if isinstance(trace_id, int) else id(trace_id), ids)
            if key in _SEEN:
                return None
            _SEEN.add(key)
            ops = Counter()
            frames = Counter()
            cur, last = None, None
            chain = []

            def flush():
                if cur is not None and chain:
                    frames[(cur, " < ".join(reversed(chain[-3:])))] += 1

            for ln in msg.splitlines():
                m = re.match(r"Buffer (\d+)(?: \[op: (.*)\])?$", ln)
                if m:
                    flush()
                    if int(m.group(1)) in uids:  # (exempt: not counted, its stack skipped)
                        cur, last, chain = None, None, []
                        continue
                    cur, last = (m.group(2) or "?")[:60], None
                    chain = []
                    ops[cur] += 1
                elif cur is not None and "deepseek_v41_flash/" in ln and "trace_alloc_diag" not in ln:
                    last = ln.strip().split("deepseek_v41_flash/")[-1][:100]
                    chain.append(last.replace('", line ', ":").replace(", in ", ":"))
                elif cur is not None and ln.startswith("  File") and last is not None:
                    pass
            flush()
            print(
                f"TRACE-ALLOC-DIAG trace {trace_id}: {len(ids)} buffers alive before replay (allocated after its capture)",
                file=sys.stdout,
                flush=True,
            )
            for k, v in ops.most_common():
                print(f"TRACE-ALLOC-DIAG   x{v} {k}", flush=True)
            for (op, fr), v in frames.most_common(40):
                print(f"TRACE-ALLOC-DIAG   x{v} {op} <- {fr}", flush=True)
            return None

    cls.verify_before_replay = staticmethod(verify)
    cls._dsv41_diag = True


_CAP = [0]
_UP_SEEN = set()


def install_upload_log():
    """DSV41_TRACE_UPLOAD_LOG=1: log (once per call site) every host -> device write (``from_torch`` with a device, ``copy_host_to_device_tensor``, ``to_device``) issued while a trace capture is open.
    Such a write is EXECUTED at capture time (ops are only recorded): the data sits in a buffer that is NOT written again by the replay, so if the buffer is freed (or was a temporary) the
    replay reads whatever the allocator left there."""
    if os.environ.get("DSV41_TRACE_UPLOAD_LOG") != "1":
        return
    import traceback

    import ttnn

    if getattr(ttnn, "_dsv41_upload_log", False):
        return
    ttnn._dsv41_upload_log = True
    ob, oe = ttnn.begin_trace_capture, ttnn.end_trace_capture

    def bt(*a, **k):
        _CAP[0] += 1
        return ob(*a, **k)

    def et(*a, **k):
        r = oe(*a, **k)
        _CAP[0] = max(0, _CAP[0] - 1)
        return r

    ttnn.begin_trace_capture, ttnn.end_trace_capture = bt, et

    def wrap(name, pick_dev):
        f = getattr(ttnn, name)

        def w(*a, **k):
            if _CAP[0] and pick_dev(a, k):
                fr = [
                    f"{x.filename.split('deepseek_v41_flash/')[-1]}:{x.lineno}:{x.name}"
                    for x in traceback.extract_stack()[:-1]
                    if "deepseek_v41_flash/" in x.filename
                ]
                key = (name, tuple(fr[-3:]))
                if key not in _UP_SEEN:
                    _UP_SEEN.add(key)
                    print(f"TRACE-UPLOAD {name} during capture <- {' > '.join(fr[-4:])}", flush=True)
            return f(*a, **k)

        setattr(ttnn, name, w)

    wrap("from_torch", lambda a, k: k.get("device") is not None)
    wrap("copy_host_to_device_tensor", lambda a, k: True)
    wrap("to_device", lambda a, k: True)
