#!/usr/bin/env python3
"""Sample host memory once a second while a dit-perf campaign runs.

usage: memprobe.py RUN_DIR OUT_CSV

Columns (all kB unless noted):
  used      MemTotal - MemAvailable: memory the kernel cannot give back (the real "host DRAM in use")
  anon      AnonPages, system wide
  cache     Cached (page cache, reclaimable)
  shmem     Shmem
  mapped    Mapped
  hugetlb   Hugetlb
  swap      SwapTotal - SwapFree
  psi_some  /proc/pressure/memory "some avg10" (percent of time tasks stalled on memory)
  t_rss, t_anon, t_file, t_shmem   sum over the test process tree (pytest and its children)
  t_hwm     sum of the kernel's own VmHWM (peak RSS) over the same tree
  case      case whose pytest.log was written most recently under RUN_DIR
"""
import csv
import glob
import os
import sys
import time

run_dir, out_csv = sys.argv[1], sys.argv[2]
INTERVAL = 1.0


def kv(path):
    d = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                d[k.strip()] = v.strip()
    except OSError:
        pass
    return d


def kb(d, k):
    try:
        return int(d.get(k, "0").split()[0])
    except (ValueError, IndexError):
        return 0


def ppid_map():
    m = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
            m[int(p)] = int(s[s.rindex(")") + 2 :].split()[1])
        except (OSError, ValueError):
            pass
    return m


def roots():
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                c = f.read()
        except OSError:
            continue
        if b"pytest" in c and b"--timeout" in c and b"--basetemp" in c:
            out.append(int(p))
    return out


def tree(rs, pm):
    kids = {}
    for p, pp in pm.items():
        kids.setdefault(pp, []).append(p)
    seen, stack = set(), list(rs)
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(kids.get(p, []))
    return seen


def active_case():
    best, name = 0.0, ""
    for f in glob.glob(os.path.join(run_dir, "*", "pytest.log")):
        try:
            m = os.path.getmtime(f)
        except OSError:
            continue
        if m > best:
            best, name = m, os.path.basename(os.path.dirname(f))
    return name


cols = [
    "t",
    "case",
    "used",
    "anon",
    "cache",
    "shmem",
    "mapped",
    "hugetlb",
    "swap",
    "psi_some",
    "t_rss",
    "t_anon",
    "t_file",
    "t_shmem",
    "t_hwm",
    "t_procs",
]
t0 = time.time()
with open(out_csv, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    while True:
        mi = kv("/proc/meminfo")
        psi = 0.0
        try:
            with open("/proc/pressure/memory") as f:
                for line in f:
                    if line.startswith("some"):
                        psi = float(line.split("avg10=")[1].split()[0])
        except (OSError, ValueError, IndexError):
            pass
        rs = roots()
        pids = tree(rs, ppid_map()) if rs else set()
        rss = anon = fil = shm = hwm = 0
        for p in pids:
            st = kv(f"/proc/{p}/status")
            rss += kb(st, "VmRSS")
            anon += kb(st, "RssAnon")
            fil += kb(st, "RssFile")
            shm += kb(st, "RssShmem")
            hwm += kb(st, "VmHWM")
        w.writerow(
            [
                round(time.time() - t0, 1),
                active_case(),
                kb(mi, "MemTotal") - kb(mi, "MemAvailable"),
                kb(mi, "AnonPages"),
                kb(mi, "Cached"),
                kb(mi, "Shmem"),
                kb(mi, "Mapped"),
                kb(mi, "Hugetlb"),
                kb(mi, "SwapTotal") - kb(mi, "SwapFree"),
                psi,
                rss,
                anon,
                fil,
                shm,
                hwm,
                len(pids),
            ]
        )
        fh.flush()
        time.sleep(INTERVAL)
