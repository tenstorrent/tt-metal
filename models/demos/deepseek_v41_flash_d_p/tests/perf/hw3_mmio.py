# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.3 (DS41-536): the probe's MMIO / command-queue hook (hw3_mmio.c) from Python.

``Hook(out_dir, main_tid)`` builds and loads the library (named by its source hash, as hw2_sampler.build), patches the
GOT entries of tt-metal / UMD (write32_to_device, read32_from_device, memcpy_to/from_device, fetch_queue_write,
fetch_queue_reserve_back, issue_queue_reserve, issue_queue_push_back) and records while enabled. Every
fetch_queue_write and issue_queue_push_back is kept (``all_fq``), the other calls at or above ``thr_us``. Times are
CLOCK_MONOTONIC ns (= time.perf_counter()). ``chip_of`` maps a store address to /dev/tenstorrent/N via /proc/self/maps.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {1: "w32", 2: "r32", 3: "mtd", 4: "mfd", 5: "fq", 6: "fqr", 7: "iqr", 8: "iqp"}
REC = np.dtype(
    [("t", "<u8"), ("dur", "<u4"), ("tid", "<u4"), ("a", "<u8"), ("b", "<u8"), ("kind", "<u4"), ("x", "<u4")]
)


def build(out_dir: str) -> str:
    src = os.path.join(HERE, "hw3_mmio.c")
    tag = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    so = os.path.join(out_dir, f"hw3_mmio.{tag}.so")
    if not os.path.exists(so):
        os.makedirs(out_dir, exist_ok=True)
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so + ".tmp", src, "-ldl"])
        os.replace(so + ".tmp", so)
    return so


def dev_maps(text: str | None = None) -> list:
    """[(lo, hi, N)]: the process's mappings of /dev/tenstorrent/N (the TLB windows / BARs)."""
    text = open("/proc/self/maps").read() if text is None else text
    out = []
    for line in text.splitlines():
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+) \S+ \S+ \S+ \S+\s+/dev/tenstorrent/(\d+)", line)
        if m:
            out.append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))))
    return sorted(out)


def chip_of(addrs: np.ndarray, maps: list) -> np.ndarray:
    """/dev/tenstorrent/N of every address (-1: not a device mapping)."""
    lo = np.array([m[0] for m in maps], dtype=np.uint64)
    hi = np.array([m[1] for m in maps], dtype=np.uint64)
    n = np.array([m[2] for m in maps], dtype=np.int64)
    a = np.asarray(addrs, dtype=np.uint64)
    k = np.searchsorted(lo, a, side="right") - 1
    ok = (k >= 0) & (a < hi[np.clip(k, 0, len(hi) - 1)])
    return np.where(ok, n[np.clip(k, 0, len(n) - 1)], -1)


class Hook:
    def __init__(self, out_dir: str, main_tid: int, capacity: int = 4_000_000, thr_us: float = 20.0):
        self.lib = ctypes.CDLL(build(out_dir))
        self.lib.hw3_install.restype = ctypes.c_int
        self.lib.hw3_install.argtypes = [ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        self.lib.hw3_drain.restype = ctypes.c_size_t
        self.lib.hw3_drain.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.lib.hw3_totals.argtypes = [ctypes.c_void_p]
        self.lib.hw3_smm.restype = ctypes.c_int
        self.lib.hw3_smm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self.cap = capacity
        n = self.lib.hw3_install(capacity, int(thr_us * 1e3), 0, main_tid)
        assert n > 0, f"hw3_install: {n} (no GOT entry patched / an original not resolved)"
        self.patched = n
        self.buf = np.zeros(capacity, dtype=REC)

    def enable(self, on: bool) -> None:
        self.lib.hw3_enable(1 if on else 0)

    def drain(self) -> tuple:
        """(records, overflowed, totals {kind: (main n, main ms, other n, other ms)})."""
        w = self.lib.hw3_drain(self.buf.ctypes.data, self.cap)
        recs = self.buf[: min(w, self.cap)].copy()
        tot = np.zeros(9 * 2 * 2, dtype=np.uint64)
        self.lib.hw3_totals(tot.ctypes.data)
        tot = tot.reshape(9, 2, 2)
        totals = {
            KINDS[k]: (int(tot[k, 0, 0]), tot[k, 0, 1] / 1e6, int(tot[k, 1, 0]), tot[k, 1, 1] / 1e6) for k in KINDS
        }
        return recs, w > self.cap, totals

    def smm(self) -> dict:
        """{SystemMemoryManager this: its first fetch-queue store address}."""
        a = np.zeros(64, dtype=np.uint64)
        b = np.zeros(64, dtype=np.uint64)
        k = self.lib.hw3_smm(a.ctypes.data, b.ctypes.data, 64)
        return {int(a[i]): int(b[i]) for i in range(k)}

    def close(self) -> None:
        self.lib.hw3_uninstall()
