# SPDX-License-Identifier: Apache-2.0
"""Engram rows from host RAM. Tables: lookups (hash ids, packed rows, normalised bf16 tiles). TokenLoop: the host thread
that answers each token sampled on the device with its rows in L1 of all chips; kernel side kernels/engram_loop.hpp.

Token loop protocol. Every feed has a number, counted from 1 without gaps by both sides:
- a decode step ends with engram::publish(tokens) in the kernel: one feed, answered with the rows of the next step;
- TokenLoop.reload(...) is one feed too: the rows of a step whose tokens the host supplies. The step that starts from it
  must wait for that number, so the kernel's counter also advances by one at a reload."""
import ctypes as C
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.environ.get("HY41_WORK", "/home/ttuser/bringup-hy41-opus56/work") + "/engram"
RAW, TILE = 0, 1  # rows as [B][16][98] packed bytes, or [B, 1536] normalised bf16 in tiles of height B
_lib = None


def lib():
    global _lib
    if _lib is None:
        so, src = f"{HERE}/build/libengram.so", f"{HERE}/engram.cpp"
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            os.makedirs(f"{HERE}/build", exist_ok=True)
            tmp = f"{so}.{os.getpid()}"
            subprocess.check_call([f"{HERE}/build.sh", tmp])
            os.replace(tmp, so)
        d = _lib = C.CDLL(so)
        P, I, Q, D = C.c_void_p, C.c_int, C.c_int64, C.c_double
        sig = dict(eng_error=(C.c_char_p, []), eng_open=(P, [C.c_char_p, P, P, P, P, P, I, I, P, I, I]),
                   eng_close=(None, [P]), eng_populate=(None, [P, I]), eng_warm=(None, [P, D]), eng_ids=(None, [P, P, Q, P]),
                   eng_rows=(I, [P, P, Q, I, I, P, I]), eng_bench=(None, [P, I, I, Q, P]),
                   eng_loop_open=(P, [P, P, I, P, I, I, I, I, I, P, I, D]), eng_loop_iova=(C.c_uint64, [P, I]),
                   eng_loop_layer_bytes=(C.c_uint64, [P]), eng_loop_mark=(None, [P, C.c_uint32]),
                   eng_loop_reload=(I, [P, C.c_uint64, I, P, P]), eng_loop_tokens=(I, [P, C.c_uint64, P, D]),
                   eng_loop_served=(C.c_uint64, [P]), eng_loop_look=(None, [P, P]), eng_loop_state=(I, [P]), eng_loop_hist=(None, [P, P, P]),
                   eng_loop_abort=(None, [P]), eng_loop_selftest=(Q, [P, I, Q, D, I, P]), eng_loop_close=(None, [P]), eng_loop_play=(I, [P, C.c_uint64, P, P]))  # fmt: skip
        for k, (r, a) in sig.items():
            f = getattr(d, k)
            f.restype, f.argtypes = r, a
    return _lib


def _err():
    return OSError(lib().eng_error().decode())


def _i32(x):
    return np.ascontiguousarray(np.asarray(x), dtype=np.int32)


class Tables:
    """keep_warm: seconds per pass of a background thread that reads every page, so that they stay in memory (0: off).
    ram=True: the tables in this process's memory on 2 MB pages (64.7 GB, not evictable except by swap).
    cached=True reads the files through the page cache: faster if they are in it, twice the memory if they are not.
    ram=False: the files mapped, shared through the page cache (evictable, slower); populate=True reads them all now."""

    def __init__(self, path=TABLES, ram=True, populate=True, threads=4, cached=False, keep_warm=60.0):
        m = np.load(f"{path}/meta.npz")
        self.layers, self.pad = [int(v) for v in m["layers"]], int(m["pad_id"])
        a = [_i32(m["layers"]), m["moduli"].sum(1).astype(np.int64), m["moduli"].astype(np.int64),
             m["multipliers"].astype(np.int64), _i32(m["lookup"]), m["norms"].astype(np.float32)]  # fmt: skip
        a = [np.ascontiguousarray(v) for v in a]
        p = [v.ctypes.data for v in a]
        self.rows_per_layer = a[1].tolist()
        self.h = lib().eng_open(path.encode(), *p[:5], a[4].shape[1], self.pad, p[5], (2 if cached else 1) if ram else 0,
                              threads)  # fmt: skip
        if not self.h:
            raise _err()
        if not ram and populate:
            lib().eng_populate(self.h, threads)
        if keep_warm:
            lib().eng_warm(self.h, keep_warm)

    def close(self):
        if self.h:
            lib().eng_close(self.h)
            self.h = None

    def row_ids(self, tokens):
        """tokens: ids of positions start-2 .. end-1 (pad id before position 0) -> [end-start, 4, 16]"""
        t = _i32(tokens)
        out = np.empty((len(t) - 2, 4, 16), np.int64)
        lib().eng_ids(self.h, t.ctypes.data, len(t) - 2, out.ctypes.data)
        return out

    def raw(self, tokens, threads=4):
        """-> uint8 [4, n, 16, 98]: 96 e4m3 codes, then the row's largest magnitude in bf16"""
        t = _i32(tokens)
        out = np.empty((4, len(t) - 2, 16, 98), np.uint8)
        if lib().eng_rows(self.h, t.ctypes.data, len(t) - 2, RAW, 16, out.ctypes.data, threads):
            raise _err()
        return out

    def tiles(self, tokens, tile_h=32, threads=4, out=None):
        """Normalised rows (the reference's engram_vec) as bf16 bits in tiles of height 1, 16 or 32:
        uint16 [4, tile rows, 48, tile_h * 32]; rows past the end are zero."""
        t = _i32(tokens)
        n = len(t) - 2
        shape = (4, -(-n // tile_h), 48, tile_h * 32)
        out = np.empty(shape, np.uint16) if out is None else out
        assert out.shape == shape and out.dtype == np.uint16 and out.flags.c_contiguous
        if lib().eng_rows(self.h, t.ctypes.data, n, TILE, tile_h, out.ctypes.data, threads):
            raise _err()
        return out

    def bench(self, users, fmt, n=20000):
        out = np.empty(n, np.float32)
        lib().eng_bench(self.h, users, fmt, n, out.ctypes.data)
        return out


class TokenLoop:
    """dest[layer] = (x0, y0, x1, y1, l1_addr): the cores (translated NoC0) and address that receive the layer's rows,
    the same on every chip; the region is region_bytes() long, 64-byte aligned and zeroed before the first program.
    devices[c] = number of /dev/tenstorrent/<n> of mesh column c.
    cpus: one spinning thread per entry, -1 = not bound. Two threads: a feed is answered by whichever sees it first, so
    a step only waits for the scheduler when both have lost their CPU. After idle_us without a feed they sleep-poll."""

    def __init__(self, tables, devices, dest, fmt=TILE, pull=False, slots=1, max_bucket=16, ordering=2, cpus=(-1, -1),
                 idle_us=50000.0):  # fmt: skip
        self.tables, self.fmt, self.slots, self.nchips = tables, fmt, slots, len(devices)
        d, v, u = np.ascontiguousarray(np.asarray(dest, np.uint32)), _i32(devices), _i32(cpus)
        assert d.shape == (4, 5) and (d[:, 4] % 64 == 0).all()
        self.h = lib().eng_loop_open(tables.h, v.ctypes.data, len(v), d.ctypes.data, fmt, int(pull), slots, max_bucket,
                                     ordering, u.ctypes.data, len(u), idle_us)  # fmt: skip
        if not self.h:
            raise _err()
        self.layer_bytes = lib().eng_loop_layer_bytes(self.h)

    @staticmethod
    def region_bytes(fmt=TILE, slots=1, max_bucket=16):
        return 64 + slots * (((3072 if fmt else 1568) * max_bucket + 63) // 64 * 64)

    def host_addr(self, chip):
        """64-bit PCIe address of the pinned page for this chip's kernels: token line at +0, staging at +4096"""
        return lib().eng_loop_iova(self.h, chip)

    def mark(self, v):
        lib().eng_loop_mark(self.h, v)

    def reload(self, seq, last3, mode):
        """last3 [B][3] ids at position-2, -1, position; mode[b] 0 inactive, 1 take last3, 2 keep the device's own,
        3 take last3, and on every later line words b, b + 1, b + 2: the rows are one text. Refused: 3 beside 1 or 2, 3 beyond row 13, 2 for a row last fed in mode 3"""
        k, m = _i32(last3), _i32(mode)
        assert k.shape == (len(m), 3)
        if lib().eng_loop_reload(self.h, seq, len(m), m.ctypes.data, k.ctypes.data):
            raise _err()

    def tokens(self, seq, timeout_s=10.0):
        """The 16 ids the device published as feed `seq` (0x1ffff: none); no device read needed."""
        out = np.empty(16, np.int32)
        r = lib().eng_loop_tokens(self.h, seq, out.ctypes.data, timeout_s * 1e6)
        if r:
            raise TimeoutError(f"feed {seq}: no tokens; {self.look()}") if r > 0 else KeyError(f"feed {seq}: a reload, or too old")
        return out

    def look(self):
        """where both sides stand, in words"""
        w = np.empty(21, np.int64)
        lib().eng_loop_look(self.h, w.ctypes.data)
        served, claimed, taken, given, error = (int(v) for v in w[16:])
        tags = sorted({int(v) >> 17 for v in w[:16]})
        return f"host loop: feeds served {served}, claimed {claimed}, reloads taken {taken} of {given}, error {error}; the device's line has tags {tags} (next would be {(served + 1) & 0x7FFF})"

    @property
    def served(self):
        return lib().eng_loop_served(self.h)

    @property
    def failed(self):
        return bool(lib().eng_loop_state(self.h))

    def host_times(self):
        """histograms (4096 bins of 50 ns) of the host's time per feed: to the first layer's flags, to the last's"""
        a = np.empty((2, 4096), np.uint32)
        lib().eng_loop_hist(self.h, a[0].ctypes.data, a[1].ctypes.data)
        return a

    def selftest(self, users, steps, gap_us, every=1000):
        """only for devices=[]: see eng_loop_selftest"""
        out = np.empty(steps, np.float32)
        return out[: lib().eng_loop_selftest(self.h, users, steps, gap_us, every, out.ctypes.data)]

    def play(self, seq, tokens=None):
        """only for devices=[]: see eng_loop_play -> uint8 [4, layer_bytes]"""
        out, t = np.zeros((4, self.layer_bytes), np.uint8), None if tokens is None else _i32(tokens)
        assert t is None or t.shape == (16,)
        if lib().eng_loop_play(self.h, seq, t.ctypes.data if t is not None else None, out.ctypes.data):
            raise TimeoutError(f"feed {seq}: {self.look()}")
        return out

    def abort(self):
        """stops the thread and releases every kernel that waits for rows (its wait returns false)"""
        lib().eng_loop_abort(self.h)

    def close(self):
        """after the last program that uses the loop has finished, before the mesh is closed"""
        if self.h:
            lib().eng_loop_close(self.h)
            self.h = None
