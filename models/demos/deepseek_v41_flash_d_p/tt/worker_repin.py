# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WR.1 (HOST_WORKER_REPIN, HW.3 wk / DS41-546): tt-metal's pinned dispatch workers off CPUs a foreign busy-poller holds.

tt-metal pins one dispatch worker per chip to one CPU (CPUs 0-31 on the Galaxy host). A thread of another process that
is pinned to one CPU and busy-polls it (the Weka client's root ``wekanode`` frontends on CPUs 1 / 2, 99 %) shares that
CPU with our worker: HW.3 measured 28 ms a back-to-back run of runqueue wait for each of the two workers there (0.9 ms
after the move), and every mesh-wide parallel_for (an engram upload's enqueue, a mesh dispatch) waits for the slowest.

``ensure()`` applies the setting's value when it differs from the applied one: at model load (tt/model.py), at the start
of every chunk (begin_chunk / begin_packed: one settings read and a compare) and in hooks.batch_call_apply. on = read
the live box (``plan``):
  - contended CPUs: a thread of ANOTHER process, pinned to that one CPU, on-CPU >= ``SHARE`` of a ``WINDOW_S`` window;
  - our pinned workers: threads of this process whose affinity is one CPU and that have run (on the Galaxy host one
    per chip on CPUs 0-31 and one per chip on CPUs 32-63: every CPU holds one of ours);
  - each worker on a contended CPU moves to a free CPU (allowed to this process, not contended, its SMT sibling not
    contended, one moved worker a CPU; the least loaded by our pinned threads' on-CPU time first, then the highest)
    with sched_setaffinity.
off = every moved thread back to its CPU. Nothing box-specific is hard-coded; no contended CPU = nothing moved. No
device input, no program, no per-chunk value: the scan runs once a change of the value (load), never per chunk.
A refused move (EPERM, a seccomp filter, a cgroup cpuset) costs one warning and leaves every thread where it was.
"""

from __future__ import annotations

import os
import threading
import time
import warnings

WINDOW_S = 0.25  # the busy-poller scan's window (s)
SHARE = 0.5  # on-CPU share of the window that makes a foreign pinned thread a busy-poller

_LOCK = threading.Lock()
_STATE = {"applied": "off", "failed": False, "moves": {}, "contended": []}


def _on_cpu_ns(path: str) -> int | None:
    """The thread's on-CPU ns (schedstat), None if it cannot be read (exited, no permission)."""
    try:
        with open(path + "/schedstat") as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _foreign_tasks(me: int) -> dict:
    """{tid: on-CPU ns} of every thread of every other process."""
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            tasks = os.listdir(f"/proc/{p}/task")
        except OSError:
            continue
        for t in tasks:
            v = _on_cpu_ns(f"/proc/{p}/task/{t}")
            if v is not None:
                out[int(t)] = v
    return out


def busy_foreign_cpus(window_s: float = WINDOW_S, share: float = SHARE) -> set:
    """CPUs where a thread of another process, pinned to that one CPU, ran >= ``share`` of ``window_s``."""
    me = os.getpid()
    a = _foreign_tasks(me)
    t0 = time.monotonic()
    time.sleep(window_s)
    b = _foreign_tasks(me)
    dt = (time.monotonic() - t0) * 1e9
    out = set()
    for t, v in b.items():
        if t in a and v - a[t] >= share * dt:
            try:
                cpus = os.sched_getaffinity(t)
            except OSError:
                continue
            if len(cpus) == 1:
                out |= cpus
    return out


def pinned_threads() -> list:
    """[(cpu, tid, on-CPU ns)] of this process's threads pinned to one CPU."""
    w = []
    for t in os.listdir("/proc/self/task"):
        try:
            cpus = os.sched_getaffinity(int(t))
        except OSError:
            continue
        if len(cpus) == 1:
            w.append((next(iter(cpus)), int(t), _on_cpu_ns(f"/proc/self/task/{t}") or 0))
    return sorted(w)


def pinned_workers() -> list:
    """[(cpu, tid)] of this process's threads pinned to one CPU that have run (tt-metal's per-chip dispatch workers on
    CPUs 0-31 and, on the Galaxy host, a second pinned thread a chip on CPUs 32-63)."""
    return [(c, t) for c, t, ns in pinned_threads() if ns > 0]


def _siblings(c: int) -> set:
    try:
        with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
            txt = f.read().strip()
    except OSError:
        return {c}
    out = set()
    for part in txt.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def _allowed() -> set:
    """CPUs this process may use: the union of its threads' affinities (the main thread may be narrower)."""
    out = set()
    for t in os.listdir("/proc/self/task"):
        try:
            out |= os.sched_getaffinity(int(t))
        except OSError:
            continue
    return out or set(os.sched_getaffinity(0))


def free_cpus(contended: set, load: dict, allowed: set) -> list:
    """CPUs for the moved workers: allowed, not contended, their SMT sibling not contended; the least loaded first
    (``load``: cpu -> on-CPU ns of our pinned threads there; every CPU may hold one of ours), then the highest."""
    ok = [c for c in allowed if c not in contended and not (_siblings(c) & contended)]
    return sorted(ok, key=lambda c: (load.get(c, 0), -c))


def plan(contended: set | None = None) -> dict:
    """{tid: (from cpu, to cpu)} for the box as it is now (``contended``: the scan's result, default a live scan)."""
    if contended is None:
        contended = busy_foreign_cpus()
    _STATE["contended"] = sorted(contended)
    pt = [(c, t, ns) for c, t, ns in pinned_threads() if ns > 0]
    hit = [(c, t) for c, t, _ in pt if c in contended]
    if not hit:
        return {}
    load = {}
    for c, _, ns in pt:
        load[c] = load.get(c, 0) + ns
    free = free_cpus(contended, load, _allowed())
    return {t: (c, dst) for (c, t), dst in zip(hit, free)}


def _fail(err: OSError) -> None:
    _STATE["failed"] = True
    warnings.warn(
        f"HOST_WORKER_REPIN=on: sched_setaffinity refused ({err}); the dispatch workers stay where they are "
        "(box alternative: move the busy-pollers' cores, root)",
        RuntimeWarning,
        stacklevel=3,
    )


def _apply_on(contended: set | None = None) -> None:
    try:
        moves = plan(contended)
    except OSError as e:  # (no /proc: nothing to read)
        _fail(e)
        return
    done = _STATE["moves"]
    for t, (c, dst) in moves.items():
        try:
            os.sched_setaffinity(t, (dst,))
        except ProcessLookupError:
            continue  # (the thread exited meanwhile)
        except OSError as e:
            _fail(e)
            _restore()
            return
        done[t] = (c, dst)
    _STATE["applied"] = "on"


def _restore() -> None:
    for t, (c, _) in _STATE["moves"].items():
        try:
            os.sched_setaffinity(t, (c,))
        except OSError:
            pass  # (exited)
    _STATE["moves"] = {}
    _STATE["applied"] = "off"


def apply(value: str, contended: set | None = None) -> str:
    """Put the workers to ``value`` (on / off) if they are not there already; returns the applied value.
    ``contended``: the CPUs to treat as busy-polled (tests; default: the live scan)."""
    with _LOCK:
        if value == _STATE["applied"] or (value == "on" and _STATE["failed"]):
            return _STATE["applied"]
        if value == "on":
            _apply_on(contended)
        else:
            _restore()
        return _STATE["applied"]


def ensure() -> str:
    """The HOST_WORKER_REPIN setting's value applied (model load, every chunk's begin; a compare when unchanged)."""
    from .settings import settings

    want = settings.get("HOST_WORKER_REPIN")
    if want == _STATE["applied"] or (want == "on" and _STATE["failed"]):
        return _STATE["applied"]
    return apply(want)


def applied() -> str:
    return _STATE["applied"]


def moves() -> dict:
    """{tid: (from cpu, to cpu)} of the threads moved while on."""
    return dict(_STATE["moves"])
