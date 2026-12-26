# SPDX-License-Identifier: Apache-2.0
"""Engram lookups on the host: load time, RAM, time per call with random tokens, prefill rate. No device, no ttnn.
python tools/probes/f_lookup.py ram|file [drop] [/dir]   (drop: evict the files from the page cache first = cold start)"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tt/engram"))
import engram as E

mode = sys.argv[1]
if "drop" in sys.argv:
    for l in (1, 11, 21, 31):
        fd = os.open(f"{E.TABLES}/layer{l}.e4m3", os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def mem():
    s = dict(l.split(":") for l in open("/proc/self/smaps_rollup").read().splitlines()[1:])
    return {k: round(int(s[k].split()[0]) / 1e6, 1) for k in ("Rss", "Anonymous", "AnonHugePages", "FilePmdMapped")}


t0 = time.time()
path = next((a for a in sys.argv[2:] if a[0] == "/"), E.TABLES)  # e.g. a copy in /dev/shm
t = E.Tables(path, ram=mode == "ram", populate=False, keep_warm=0, cached=path != E.TABLES, threads=8)
print(f"open {mode}: {time.time() - t0:.1f} s, load average {os.getloadavg()[0]:.0f}, GB {mem()}", flush=True)


def lat(tag):
    for users in (1, 16):
        for fmt in (E.RAW, E.TILE):
            b = t.bench(users, fmt, 20000 if users == 1 else 5000)
            q = [float(b[int(len(b) * p)]) for p in (0.5, 0.99, 0.999)]
            print(f"{tag} {users} users {'tile' if fmt else 'raw'}: us median {q[0]:.2f} p99 {q[1]:.2f} p99.9 {q[2]:.2f} max {b[-1]:.1f}", flush=True)  # fmt: skip


if mode == "file":
    b = t.bench(1, E.RAW, 300)
    print(f"file, not populated, first 300 lookups: us median {b[150]:.0f} p99 {b[297]:.0f} max {b[-1]:.0f}", flush=True)
    t0 = time.time()
    E.lib().eng_populate(t.h, 4)
    print(f"populate {time.time() - t0:.1f} s, GB {mem()}", flush=True)
lat(mode)
g = np.random.default_rng(0)
if "quick" in sys.argv:
    sys.exit()
for n in (2048, 4096, 8192):
    tok = g.integers(0, 120000, n + 2)
    out = np.empty((4, n // 32, 48, 1024), np.uint16)
    for th in (1, 4, 8):
        r = []
        for _ in range(20):
            tok = g.integers(0, 120000, n + 2)
            t0 = time.perf_counter()
            t.tiles(tok, 32, th, out)
            r.append(time.perf_counter() - t0)
        print(f"prefill {n} tokens, tiles, {th} threads: {np.median(r) * 1e3:.2f} ms = {n / np.median(r) / 1e6:.2f} M tokens/s")
