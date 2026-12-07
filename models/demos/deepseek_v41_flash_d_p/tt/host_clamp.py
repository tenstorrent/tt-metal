# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""UC.1 (HOST_UCLAMP, HW.2 / DS41-535): uclamp_min 1024 on every thread of the process.

The host runs acpi-cpufreq with the schedutil governor: after a thread blocks (the engram chain's wait in layer 1, a
sync, the mesh API mutex) schedutil decays its CPU's utilization and drops the core to 2.30 / 1.50 GHz for
milliseconds after it wakes. A utilization clamp (sched_setattr, SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS |
SCHED_FLAG_UTIL_CLAMP_MIN, util_min 1024) makes schedutil request the top frequency whenever the thread is runnable;
an idle thread does not raise the clock. Unprivileged on this kernel (it lowers nothing), reversible.

``ensure()`` applies the setting's value when it differs from the applied one: at model load (tt/model.py) and at the
start of every chunk (begin_chunk / begin_packed: one settings read and a compare; the sweep only when the value
changed, so one load serves both sides of an interleaved A/B). on = every thread in /proc/self/task (the dispatch
workers, torch's threads, the engram-async worker, the engram C++ pool and chain thread, the main thread) gets
util_min 1024, each thread's previous util_min kept; new threads inherit the clamp from the thread that creates them
(clone copies uclamp requests), and the engram C++ pool's workers and the chain thread set it themselves when they
start (tt/csrc/engram_host.cpp ``set_uclamp_min``: they start lazily). off = every thread back to the util_min it had
before (a thread that started while on: the main thread's previous value). No device input, no program, no per-chunk
value. A kernel that refuses (no CONFIG_UCLAMP_TASK, a seccomp filter, another architecture) costs one warning and
leaves the threads as they are.
"""

from __future__ import annotations

import ctypes
import os
import platform
import threading
import warnings

UCLAMP_MAX = 1024
_FLAGS = 0x08 | 0x10 | 0x20  # SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN
_SYSCALLS = {"x86_64": (314, 315), "aarch64": (274, 275)}  # (sched_setattr, sched_getattr)


class _SchedAttr(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("sched_policy", ctypes.c_uint32),
        ("sched_flags", ctypes.c_uint64),
        ("sched_nice", ctypes.c_int32),
        ("sched_priority", ctypes.c_uint32),
        ("sched_runtime", ctypes.c_uint64),
        ("sched_deadline", ctypes.c_uint64),
        ("sched_period", ctypes.c_uint64),
        ("sched_util_min", ctypes.c_uint32),
        ("sched_util_max", ctypes.c_uint32),
    ]


_LOCK = threading.Lock()
_STATE = {"applied": "off", "failed": False, "saved": {}, "base": None, "libc": None}


def _libc():
    if _STATE["libc"] is None:
        _STATE["libc"] = ctypes.CDLL(None, use_errno=True)
    return _STATE["libc"]


def _nr():
    return _SYSCALLS.get(platform.machine())


def get_util_min(tid: int) -> int | None:
    """The thread's requested util_min (sched_getattr), None if it cannot be read."""
    nr = _nr()
    if nr is None:
        return None
    a = _SchedAttr()
    if _libc().syscall(nr[1], tid, ctypes.byref(a), ctypes.sizeof(_SchedAttr), 0) != 0:
        return None
    return int(a.sched_util_min)


def set_util_min(tid: int, value: int) -> int:
    """sched_setattr(tid, util_min = value), the policy and priority kept. 0 = done, else the errno."""
    nr = _nr()
    if nr is None:
        return 38  # ENOSYS
    a = _SchedAttr()
    a.size = ctypes.sizeof(_SchedAttr)
    a.sched_flags = _FLAGS
    a.sched_util_min = value
    if _libc().syscall(nr[0], tid, ctypes.byref(a), 0) == 0:
        return 0
    return ctypes.get_errno() or 1


def _tids() -> list:
    try:
        return [int(t) for t in os.listdir("/proc/self/task")]
    except OSError:
        return [threading.get_native_id()]


def _native(value: int) -> None:
    """The engram C++ pool / chain thread's start value (-1 = leave a new thread as it inherited); only if that
    extension is loaded (engram_host_cpp.build passes the current value when it loads)."""
    from . import engram_host_cpp as EHC

    if EHC._LIB is not None and hasattr(EHC._LIB, "set_uclamp_min"):
        EHC._LIB.set_uclamp_min(int(value))


def native_value() -> int:
    """The value a native thread sets at its start (engram_host_cpp.build)."""
    return UCLAMP_MAX if _STATE["applied"] == "on" else -1


def _fail(err: int) -> None:
    _STATE["failed"] = True
    warnings.warn(
        f"HOST_UCLAMP=on: sched_setattr(util_min) refused ({os.strerror(err)}); the host threads keep their clamp "
        "(box alternative: the performance cpufreq governor, root)",
        RuntimeWarning,
        stacklevel=3,
    )


def _apply_on() -> None:
    saved = _STATE["saved"]
    main = threading.main_thread().native_id
    if _STATE["base"] is None:
        _STATE["base"] = get_util_min(main) or 0
    for tid in _tids():
        if tid not in saved:
            prev = get_util_min(tid)
            if prev is None:
                continue  # (exited)
            saved[tid] = prev
        err = set_util_min(tid, UCLAMP_MAX)
        if err == 3:  # ESRCH: the thread exited meanwhile
            saved.pop(tid, None)
            continue
        if err:
            _fail(err)
            _restore()
            return
    _STATE["applied"] = "on"
    _native(UCLAMP_MAX)


def _restore() -> None:
    saved, base = _STATE["saved"], _STATE["base"] or 0
    _native(-1)
    for tid in _tids():
        set_util_min(tid, saved.get(tid, base))  # (a thread that exited meanwhile: ESRCH, nothing to restore)
    saved.clear()
    _STATE["applied"] = "off"


def apply(value: str) -> str:
    """Put every thread to ``value`` (on / off) if it is not there already; returns the applied value."""
    with _LOCK:
        if value == _STATE["applied"] or (value == "on" and _STATE["failed"]):
            return _STATE["applied"]
        if value == "on":
            _apply_on()
        else:
            _restore()
        return _STATE["applied"]


def ensure() -> str:
    """The HOST_UCLAMP setting's value applied (model load, every chunk's begin; a compare when unchanged)."""
    from .settings import settings

    want = settings.get("HOST_UCLAMP")
    if want == _STATE["applied"] or (want == "on" and _STATE["failed"]):
        return _STATE["applied"]
    return apply(want)


def applied() -> str:
    return _STATE["applied"]
