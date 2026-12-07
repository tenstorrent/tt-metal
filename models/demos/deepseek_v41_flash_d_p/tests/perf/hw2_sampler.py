# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.2 (DS41-527): the probe's native sampler (hw2_sampler.c) and the process's thread map.

Sampler: a C thread signals the main thread every ``period_us`` and ``per_tick`` other watched threads (round robin);
each sample = (steady-clock ns, tid, pc, stack-scan return addresses). It also reads every watched thread's
/proc/self/task/<tid>/schedstat (on-CPU ns, runqueue-wait ns, slices) every ``sched_every`` ticks. Steady clock =
CLOCK_MONOTONIC = time.perf_counter() on Linux, so the samples line up with the probe's host marks.
Symbolization is offline (``symbolize``: the /proc/self/maps snapshot + nm of every mapped object).
"""

from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NF = 24


def build(out_dir: str) -> str:
    """The sampler library, named by its source's hash (a process that loaded an older build keeps that one under
    its own name: dlopen of a loaded path returns the loaded library)."""
    import hashlib

    src = os.path.join(HERE, "hw2_sampler.c")
    tag = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    so = os.path.join(out_dir, f"hw2_sampler.{tag}.so")
    if not os.path.exists(so):
        os.makedirs(out_dir, exist_ok=True)
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so + ".tmp", src])
        os.replace(so + ".tmp", so)
    return so


def threads() -> dict:
    """{tid: (comm, cpus allowed (tuple), utime + stime ticks)} of this process."""
    out = {}
    for t in os.listdir("/proc/self/task"):
        tid = int(t)
        try:
            with open(f"/proc/self/task/{t}/stat") as f:
                st = f.read()
            comm = st[st.index("(") + 1 : st.rindex(")")]
            rest = st[st.rindex(")") + 2 :].split()
            ticks = int(rest[11]) + int(rest[12])
            cpus = tuple(sorted(os.sched_getaffinity(tid)))
        except (OSError, ValueError):
            continue
        out[tid] = (comm, cpus, ticks)
    return out


def cpu_ticks() -> dict:
    """{tid: (utime, stime, last cpu, minor faults, major faults)} (clock ticks) of every thread of this process."""
    out = {}
    for t in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{t}/stat") as f:
                st = f.read()
            rest = st[st.rindex(")") + 2 :].split()
            out[int(t)] = (int(rest[11]), int(rest[12]), int(rest[36]), int(rest[7]), int(rest[9]))
        except (OSError, ValueError):
            continue
    return out


VMSTAT = (
    "pgmigrate_success",
    "compact_migrate_scanned",
    "compact_isolated",
    "compact_stall",
    "pswpin",
    "pswpout",
    "pgscan_kswapd",
    "pgscan_direct",
    "pgsteal_kswapd",
    "pgsteal_direct",
    "pgfault",
    "pgmajfault",
    "thp_collapse_alloc",
    "thp_fault_alloc",
    "workingset_refault_anon",
    "swap_ra",
    "pgdeactivate",
    "numa_pte_updates",
    "pgrotated",
)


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


_LIBC = None


def set_uclamp_min(tid: int, value: int) -> bool:
    """sched_setattr(tid, uclamp_min = value) keeping the policy and priority (unprivileged on this kernel, reversible):
    schedutil then requests at least value / 1024 of the top frequency while the thread is runnable."""
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    a = _SchedAttr()
    a.size = ctypes.sizeof(_SchedAttr)
    a.sched_flags = 0x08 | 0x10 | 0x20  # SCHED_FLAG_KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN
    a.sched_util_min = value
    return _LIBC.syscall(314, tid, ctypes.byref(a), 0) == 0  # (SYS_sched_setattr, x86_64)


_KPIDS = []


def sysstat() -> dict:
    """Box-wide counters: /proc/vmstat (VMSTAT), TLB shootdowns and function-call IPIs (/proc/interrupts sums),
    kcompactd / kswapd / khugepaged CPU ticks."""
    out = {}
    try:
        for line in open("/proc/vmstat"):
            k, v = line.split()
            if k in VMSTAT:
                out[k] = int(v)
    except OSError:
        pass
    try:
        for line in open("/proc/interrupts"):
            p = line.split()
            if p and p[0] in ("TLB:", "CAL:", "RES:", "LOC:"):
                out[p[0][:-1]] = sum(int(x) for x in p[1:] if x.isdigit())
    except OSError:
        pass
    if not _KPIDS:
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    comm = open(f"/proc/{d}/comm").read().strip()
                except OSError:
                    continue
                if comm.startswith(("kcompactd", "kswapd", "khugepaged")):
                    _KPIDS.append(d)
    for d in _KPIDS:
        try:
            with open(f"/proc/{d}/stat") as f:
                st = f.read()
        except OSError:
            continue
        comm = st[st.index("(") + 1 : st.rindex(")")]
        if comm.startswith(("kcompactd", "kswapd", "khugepaged")):
            rest = st[st.rindex(")") + 2 :].split()
            out[comm] = int(rest[11]) + int(rest[12])
    return out


def pinned_workers() -> list:
    """[(cpu, tid)] of the threads pinned to one CPU that have run (tt-metal's per-chip dispatch workers)."""
    w = []
    for tid, (comm, cpus, ticks) in threads().items():
        if len(cpus) == 1 and ticks > 50:
            w.append((cpus[0], tid))
    return sorted(w)


def rdpru_ok() -> bool:
    """AMD RDPRU (user-space APERF / MPERF) and RDPID available (cpuinfo flags)."""
    try:
        flags = open("/proc/cpuinfo").read().split("flags", 2)[1].split("\n", 1)[0].split()
    except (OSError, IndexError):
        return False
    return "rdpru" in flags and "rdpid" in flags


class Sampler:
    def __init__(
        self,
        out_dir: str,
        main_tid: int,
        watch: list,
        sched: list,
        period_us=250,
        per_tick=4,
        sched_every=4,
        cap=400000,
        scap=2000000,
    ):
        self.lib = ctypes.CDLL(build(out_dir))
        L = self.lib
        L.hw2_init.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
            ctypes.c_long,
            ctypes.c_int,
        ]
        for n in ("hw2_count", "hw2_scount", "hw2_samp_size", "hw2_sch_size"):
            getattr(L, n).restype = ctypes.c_long
        for n in ("hw2_ring", "hw2_sring"):
            getattr(L, n).restype = ctypes.c_void_p
        L.hw2_enable.argtypes = [ctypes.c_int]
        self.watch, self.sched = list(watch), list(sched)
        w = (ctypes.c_int * max(1, len(watch)))(*watch)
        s = (ctypes.c_int * max(1, len(sched)))(*sched)
        rc = L.hw2_init(
            main_tid, w, len(watch), s, len(sched), period_us, per_tick, sched_every, cap, scap, 1 if rdpru_ok() else 0
        )
        assert rc == 0, f"hw2_init: {rc}"
        assert L.hw2_samp_size() == 8 + 4 + 4 + 8 + 16 + 8 * NF, L.hw2_samp_size()
        self.maps = open("/proc/self/maps").read()
        self.on = False

    def enable(self, on: bool) -> None:
        self.lib.hw2_enable(1 if on else 0)
        self.on = on

    def drain(self) -> tuple:
        """-> (samples: structured array (t, tid, n, pc[NF]), sched: structured array (t, idx, run, wait, slices))."""
        L = self.lib
        n, m = L.hw2_count(), L.hw2_scount()
        dt = np.dtype(
            [
                ("t", "<i8"),
                ("tid", "<i4"),
                ("n", "<i4"),
                ("cpu", "<u4"),
                ("pad", "<u4"),
                ("aperf", "<u8"),
                ("mperf", "<u8"),
                ("pc", "<u8", (NF,)),
            ]
        )
        ds = np.dtype(
            [("t", "<i8"), ("idx", "<i4"), ("pad", "<i4"), ("run", "<u8"), ("wait", "<u8"), ("slices", "<u8")]
        )
        a = np.empty(n, dt)
        b = np.empty(m, ds)
        if n:
            ctypes.memmove(a.ctypes.data, L.hw2_ring(), n * dt.itemsize)
        if m:
            ctypes.memmove(b.ctypes.data, L.hw2_sring(), m * ds.itemsize)
        return a, b

    def stop(self) -> None:
        self.lib.hw2_stop()


# ---------------------------------------------------------------- offline symbolization
def _maps(text: str) -> list:
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 6 or "x" not in p[1]:
            continue
        lo, hi = (int(x, 16) for x in p[0].split("-"))
        out.append((lo, hi, int(p[2], 16), p[5]))
    return out


class Symbols:
    """addr -> 'object:function' from a /proc/<pid>/maps snapshot (nm -C --defined-only of each object; the file
    offset addr - map start + map offset becomes an ELF vaddr through the PT_LOAD segment that holds it)."""

    def __init__(self, maps_text: str):
        self.maps = _maps(maps_text)
        self.tab = {}
        self.loads = {}
        self.cache = {}

    def _loads(self, path):
        if path not in self.loads:
            segs = []
            try:
                out = subprocess.run(["readelf", "-lW", path], capture_output=True, text=True, timeout=60).stdout
            except Exception:  # noqa: BLE001
                out = ""
            for line in out.splitlines():
                p = line.split()
                if p and p[0] == "LOAD":
                    segs.append((int(p[1], 16), int(p[2], 16), int(p[4], 16)))
            self.loads[path] = segs
        return self.loads[path]

    @staticmethod
    def _debug_file(path):
        """The /usr/lib/debug/.build-id file of a stripped object (libc's), or None."""
        try:
            out = subprocess.run(["readelf", "-n", path], capture_output=True, text=True, timeout=60).stdout
        except Exception:  # noqa: BLE001
            return None
        for line in out.splitlines():
            if "Build ID" in line:
                b = line.split()[-1]
                f = f"/usr/lib/debug/.build-id/{b[:2]}/{b[2:]}.debug"
                return f if os.path.exists(f) else None
        return None

    def _table(self, path):
        if path not in self.tab:
            syms = []
            dbg = self._debug_file(path)
            tries = ([["nm", "-C", "--defined-only", dbg]] if dbg else []) + [
                ["nm", "-C", "--defined-only", path],
                ["nm", "-D", "-C", "--defined-only", path],
            ]
            for args in tries:
                try:
                    out = subprocess.run(args, capture_output=True, text=True, timeout=120).stdout
                except Exception:  # noqa: BLE001
                    out = ""
                for line in out.splitlines():
                    p = line.split(" ", 2)
                    if len(p) == 3 and p[1] in "tTwW" and p[0]:
                        try:
                            syms.append((int(p[0], 16), p[2]))
                        except ValueError:
                            pass
                if syms:
                    break
            syms.sort()
            self.tab[path] = (np.array([a for a, _ in syms], dtype=np.uint64), [n for _, n in syms])
        return self.tab[path]

    def name(self, addr: int) -> str:
        hit = self.cache.get(addr)
        if hit is not None:
            return hit
        res = "?"
        for lo, hi, off, path in self.maps:
            if lo <= addr < hi:
                base = os.path.basename(path)
                if not path.startswith("/"):
                    res = f"{base}:?"
                    break
                fo = addr - lo + off  # (file offset) -> ELF vaddr through the PT_LOAD that holds it
                va = fo
                for p_off, p_va, p_sz in self._loads(path):
                    if p_off <= fo < p_off + p_sz:
                        va = fo - p_off + p_va
                        break
                addrs, names = self._table(path)
                k = int(np.searchsorted(addrs, np.uint64(va), side="right")) - 1
                res = f"{base}:{names[k]}" if k >= 0 else f"{base}:?"
                break
        self.cache[addr] = res
        return res
