# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host latency probe of the Qwen4 PLE path: per-step cost of 32 lanes x 16 rows + the [32, 2048] bf16 staging.

CPU only, never opens a device. Real table = the mmapped checkpoint snapshot (read-only; its page-cache state is queried with
mincore, never evicted). Cold = a scratch file of the same row geometry on the same filesystem that this script writes and evicts
itself (posix_fadvise DONTNEED on its own file; the shared table is never evicted).

  python -m models.demos.blackhole.qwen4_35b_a3b.tools.ple_host_probe --out probe.jsonl [--steps 200] [--cold-gb 4] [--ttnn-host]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.stride_tricks import as_strided

from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleHostLookup, PleTable, ngram_ids, pread_rows

SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
)
_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def rss_mb() -> dict:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.split(":")[0] in ("VmRSS", "RssAnon", "RssFile"):
            out[line.split(":")[0]] = round(int(line.split()[1]) / 1024, 1)
    return out


def resident_fraction(mm: mmap.mmap) -> float:
    """Fraction of the mapping's pages in the page cache (mincore: a pure query, faults nothing)."""
    a = np.frombuffer(mm, dtype=np.uint8)
    pages = (len(mm) + 4095) // 4096
    vec = (ctypes.c_ubyte * pages)()
    assert _libc.mincore(ctypes.c_void_p(a.ctypes.data), len(mm), vec) == 0
    del a
    return sum(v & 1 for v in vec) / pages


def stats_us(ns: list[int]) -> dict:
    us = sorted(x / 1e3 for x in ns)
    q = lambda p: us[min(len(us) - 1, int(p * len(us)))]
    return {"n": len(us), "median_us": round(statistics.median(us), 1), "min_us": round(us[0], 1), "p95_us": round(q(0.95), 1),
            "p99_us": round(q(0.99), 1), "max_us": round(us[-1], 1)}  # fmt: skip


def timed(fn, steps) -> list[int]:
    out = []
    for s in range(steps):
        t0 = time.perf_counter_ns()
        fn(s)
        out.append(time.perf_counter_ns() - t0)
    return out


def emit(f, name, **kw):
    row = {"name": name, "loadavg1": round(os.getloadavg()[0], 1), "rss_mb": rss_mb(), **kw}
    print(json.dumps(row), flush=True)
    f.write(json.dumps(row) + "\n"), f.flush()


def real_table_resident(f, label):
    total = resident = 0
    for shard_file in sorted(
        set(json.loads((SNAPSHOT / "model.safetensors.index.json").read_text())["weight_map"].values())
    ):
        if "ngram" not in shard_file and shard_file not in {
            f"model-{i:05d}-of-00033.safetensors" for i in range(1, 12)
        }:
            continue
        fd = os.open(SNAPSHOT / shard_file, os.O_RDONLY)
        mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
        total += len(mm)
        resident += resident_fraction(mm) * len(mm)
        mm.close(), os.close(fd)
    emit(f, f"real_table_resident_fraction_{label}", value=round(resident / total, 4), gb=round(total / 1e9, 2))


def real_table_phases(f, steps, lanes, mode):
    table = PleTable.open(SNAPSHOT, mode, advise=False)  # advise=True is measured on its own below
    cfg = table.cfg
    rng = np.random.default_rng(2026 if mode == "pread" else 2027)
    tokens = rng.integers(0, cfg.vocab_size, size=(steps, lanes)).tolist()  # uniform: worst case for locality
    real_table_resident(f, f"before_{mode}")
    lookup = PleHostLookup(table, lanes)
    emit(f, f"{mode}_start")
    # first touch of fresh random rows, as found (the non-resident pages are real cold faults)
    lookup.reset()
    emit(f, f"{mode}_real_first_touch_as_found", **stats_us(timed(lambda s: lookup.step(tokens[s]), steps)))
    # same token streams again: page cache warm (and, in mmap mode, page tables warm)
    lookup.reset()
    emit(f, f"{mode}_real_warm_step", **stats_us(timed(lambda s: lookup.step(tokens[s]), steps)))
    # breakdown of the warm step on the same ids
    lookup.reset()
    x = [np.asarray(tokens[s], dtype=np.int64).reshape(lanes, 1) for s in range(steps)]
    ctxs = []
    for s in range(steps):
        ctxs.append(lookup.contexts.copy()), lookup.step(tokens[s])
    ids = [None] * steps

    def hash_only(s):
        ids[s] = ngram_ids(x[s], ctxs[s], table.eos, table.multipliers, table.head_vocab_sizes, table.head_offsets)[
            0
        ].reshape(-1)

    emit(f, f"{mode}_real_warm_hash_only", **stats_us(timed(hash_only, steps)))
    out = np.empty((lanes * cfg.ple_heads, table.width), dtype=np.int16)
    emit(f, f"{mode}_real_warm_gather_only", **stats_us(timed(lambda s: table.gather(ids[s], out), steps)))
    # 1000 more steps of fresh rows: process RSS growth
    more = rng.integers(0, cfg.vocab_size, size=(1000, lanes)).tolist()
    lk = PleHostLookup(table, lanes)
    r0 = rss_mb()
    emit(f, f"{mode}_real_1000_steps_fresh_rows", rss_before=r0, **stats_us(timed(lambda s: lk.step(more[s]), 1000)))
    if mode == "pread":  # advise=True on a warm table: the extra WILLNEED syscalls
        advised = PleHostLookup(PleTable.open(SNAPSHOT, "pread", advise=True), lanes)
        emit(f, "pread_advise_real_warm_step", **stats_us(timed(lambda s: advised.step(tokens[s]), steps)))
    if mode == "mmap":
        table.release_mappings()
        emit(f, "mmap_rss_after_release_mappings", rss_before=r0)
        # page tables dropped every step / every 16 / 64 steps (page cache stays warm): RSS-bounded variants
        for every in (1, 16, 64):
            lk = PleHostLookup(table, lanes, release_every=every)
            r0 = rss_mb()
            emit(
                f,
                f"mmap_real_warm_release_every_{every}",
                rss_before=r0,
                **stats_us(timed(lambda s: lk.step(tokens[s]), steps)),
            )
        table.release_mappings()
    return table


def cold_phases(f, steps, lanes, cold_gb, scratch):
    width, rows = 128, int(cold_gb * (1 << 30)) // 256
    path = Path(scratch) / "ple_cold_probe.bin"
    chunk = os.urandom(1 << 26)
    with open(path, "wb") as g:
        for _ in range(int(cold_gb * (1 << 30)) // len(chunk)):
            g.write(chunk)
        g.flush(), os.fsync(g.fileno())
    fd = os.open(path, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    flat = np.frombuffer(mm, dtype=np.int16, count=len(mm) // 2)
    window = as_strided(flat, shape=(flat.size - width + 1, width), strides=(2, 2), writeable=False)
    rng = np.random.default_rng(11)
    heads = lanes * 16
    ids = [rng.integers(0, rows, size=heads) for _ in range(steps)]
    out = np.empty((heads, width), dtype=np.int16)
    payload = bytearray(heads * 256)
    view = memoryview(payload)

    def evict():
        mm.madvise(mmap.MADV_DONTNEED)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        frac = resident_fraction(mm)
        assert frac < 0.02, f"scratch file still resident: {frac}"
        return round(frac, 4)

    def mmap_gather(s):
        out[:] = window[ids[s] * width]

    fds = [fd] * heads

    def pread_gather(s):
        pread_rows(fds, (ids[s] * 256).tolist(), view, 256, advise=False)

    def pread_advise(s):
        pread_rows(fds, (ids[s] * 256).tolist(), view, 256, advise=True)

    def advise_then_mmap(s):
        for r in ids[s].tolist():
            os.posix_fadvise(fd, r * 256, 256, os.POSIX_FADV_WILLNEED)
        mmap_gather(s)

    for name, fn in (("cold_mmap_fault_default", mmap_gather), ("cold_pread_no_advise", pread_gather),
                     ("cold_pread_advise_willneed", pread_advise), ("cold_advise_willneed_then_mmap", advise_then_mmap)):  # fmt: skip
        frac = evict()
        emit(f, name, resident_before=frac, **stats_us(timed(fn, steps)))
    # MADV_RANDOM on the mapping (no fault-around readahead)
    frac = evict()
    mm.madvise(mmap.MADV_RANDOM)
    emit(f, "cold_mmap_fault_madv_random", resident_before=frac, **stats_us(timed(mmap_gather, steps)))

    # a table that is mostly (97.6 %) resident, like the real one when this probe was first run: 2.4 % of the pages cold
    def partially_warm(cold_fraction=0.024):
        evict()
        pages = len(mm) // 4096
        warm = np.random.default_rng(5).random(pages) >= cold_fraction
        edges = np.flatnonzero(np.diff(np.concatenate([[0], warm.astype(np.int8), [0]])))
        for start, end in zip(edges[0::2].tolist(), edges[1::2].tolist()):
            os.posix_fadvise(fd, start * 4096, (end - start) * 4096, os.POSIX_FADV_WILLNEED)
        deadline = time.time() + 60
        while resident_fraction(mm) < 1 - cold_fraction - 0.003 and time.time() < deadline:
            time.sleep(0.2)
        return round(resident_fraction(mm), 4)

    for name, fn in (
        ("partial_cold_2.4pct_pread_no_advise", pread_gather),
        ("partial_cold_2.4pct_pread_advise_willneed", pread_advise),
    ):
        frac = partially_warm()
        emit(f, name, resident_before=frac, **stats_us(timed(fn, steps)))
    # warm references on the same scratch rows (second pass over the same ids)
    emit(f, "scratch_warm_pread_no_advise", **stats_us(timed(pread_gather, steps)))
    emit(f, "scratch_warm_pread_advise", **stats_us(timed(pread_advise, steps)))
    emit(f, "scratch_warm_mmap_second_pass", **stats_us(timed(mmap_gather, steps)))
    del flat, window
    mm.close(), os.close(fd)
    os.unlink(path)  # created by this probe


def pread_threads(f, steps, lanes):
    """Is a worker-thread gather faster? 512 rows split over N threads (os.preadv releases the GIL; the python loop does not)."""
    from concurrent.futures import ThreadPoolExecutor

    table = PleTable.open(SNAPSHOT, "pread", advise=False)
    rng = np.random.default_rng(3)
    heads = lanes * table.cfg.ple_heads
    ids = [rng.integers(0, table.rows_per_shard * table.cfg.ngram_shards, size=heads) for _ in range(steps)]
    out = np.empty((heads, table.width), dtype=np.int16)
    for nt in (1, 2, 4, 8):
        pool = ThreadPoolExecutor(nt)
        n = heads // nt

        def step(s):
            parts = [(ids[s][k * n : (k + 1) * n], out[k * n : (k + 1) * n]) for k in range(nt)]
            list(pool.map(lambda a: table.gather(*a), parts))

        emit(f, f"pread_gather_{nt}_threads", **stats_us(timed(step, steps)))
        pool.shutdown()


def ttnn_host_staging(f, steps, lanes):
    """Host-side wrap of the staging as a ttnn host tensor (no device is opened)."""
    import ttnn

    staging = torch.randn(lanes, 2048, dtype=torch.float32).to(torch.bfloat16)
    emit(
        f,
        "ttnn_from_torch_host_rowmajor_bf16",
        **stats_us(timed(lambda s: ttnn.from_torch(staging, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), steps)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--cold-gb", type=float, default=4.0)
    ap.add_argument("--cold-steps", type=int, default=200)
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--resident-only", action="store_true", help="print the page-cache residency of the table and exit")
    ap.add_argument("--skip-cold", action="store_true")
    ap.add_argument("--ttnn-host", action="store_true")
    ap.add_argument("--threads", action="store_true")
    a = ap.parse_args()
    with open(a.out, "a") as f:
        if a.resident_only:
            real_table_resident(f, "now")
            raise SystemExit(0)
        if not a.skip_real:
            for mode in ("pread", "mmap"):
                real_table_phases(f, a.steps, a.lanes, mode)
        if not a.skip_cold:
            cold_phases(f, a.cold_steps, a.lanes, a.cold_gb, a.scratch)
        if a.threads:
            pread_threads(f, a.steps, a.lanes)
        if a.ttnn_host:
            ttnn_host_staging(f, a.steps, a.lanes)
