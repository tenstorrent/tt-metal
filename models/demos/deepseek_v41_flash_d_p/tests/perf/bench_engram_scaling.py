# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU microbenchmark (no device, no ttnn; HP.2 / FIX.44 host audit): how the shipped engram host job
(ENGRAM_HOST_IMPL=cpp, HOST_HIDE=on, resident table) of one 8192-token chunk scales with the pool's threads and with
the number of packed segments, and how much of a glued chunk's job is Python around the C++ calls (GIL held on the
worker).

- ``single``: TtEngramRows.fill_tp's C++ branch: ONE engram_host_cpp.fill_job over 8192 ids, 32 chip shares (q 256).
- ``glued kxS``: TtEngramRows.fill_tp_glued's C++ branch, replayed call for call: the staging's tile-row views
  (256 of 32 rows), then per segment one fill_job(ids, sub, q=32) and the _OUTS pop (tt/engram.py fill_tp_glued).
- Columns: wall of the whole job in the calling thread; the C++ hash and gather ms it reports; Python = wall - both.
- ``fresh``: HP.1's timed runs read the SAME ids (the same table rows) every run, so their rows are hot in the CPU's
  caches and TLB; fresh traffic reads new rows every chunk. ``N_FRESH`` distinct 8192-token chunks of the canonical
  prompt, all their rows written first; then per chunk: 1 GiB streamed through the caches (the L3 is 256 MB), the
  chunk once (cold), and right again (hot); single and glued 4x2048, 24 threads.
- ``onecall kxS`` (EH.1, ENGRAM_GLUED_ONECALL=on): the same glued job as ONE engram_host_cpp.glued_job call (one
  hash and one gather parallel_for over every segment, the tile-row addresses made once).
- ``spin``: the same while another Python thread holds the GIL whenever it may (the main thread's dispatch at its
  worst), at Python's default 5 ms switch interval (the shipped cpp path leaves it there).

Rows: layer 1's real row ids when this host has the checkpoint's hasher and the canonical prompt (else synthetic) in
a sparse anonymous table of the real table's size (384M x 272 B), so the gather's page / TLB pattern is the real one.
Median of ``REPS`` calls ``GAP_S`` apart (pool threads asleep at each call, as in the model: two jobs a chunk).

    PYTHONPATH=$PWD python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/bench_engram_scaling.py
"""

from __future__ import annotations

import mmap
import os
import statistics
import threading
import time

import numpy as np
import torch

from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp

CHUNK, CHIPS, REPS, GAP_S = 8192, 32, 25, 0.003
THREADS = (8, 16, 24, 32, 48, 63)
N_FRESH = 5  # (the canonical prompt has 56320 tokens: 6 chunks of 8192)
SEGMENTS = (1, 2, 4, 8)


def inputs():
    from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import real, synthetic_hasher

    r = real()
    if r is not None and r[1].numel() >= 2 * CHUNK:
        hs, prompt, _ = r
        ids, tail, n_rows, kind = (
            prompt[CHUNK : 2 * CHUNK],
            hs.token_map[prompt[CHUNK - 3 : CHUNK]],
            384_006_168,
            "real",
        )
    else:
        hs = r[0] if r is not None else synthetic_hasher(0)
        ids = torch.randint(0, 129_280, (CHUNK,), generator=torch.Generator().manual_seed(0))
        tail = hs.token_map[:3].clone()
        n_rows = 384_006_168 if r is not None else int(hs.offsets[0, -1] + hs.primes[0, -1, -1])
        kind = "real hasher, random ids" if r is not None else "synthetic"
    layer = hs.layer_ids[0]
    ids = ids.reshape(-1).long().contiguous()
    tail = tail.long().contiguous()
    h, _ = cpp.ngram_hashes(hs, ids, layer, tail, 16)
    buf = mmap.mmap(
        -1, n_rows * 272, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0x4000)
    )
    packed = np.frombuffer(buf, dtype=np.uint8).reshape(n_rows, 272)
    u = torch.unique(h).numpy()
    packed[u] = np.random.default_rng(0).integers(0, 256, (u.size, 272), dtype=np.uint8)
    q = CHUNK // CHIPS
    nbytes = q * 24 * 256 * 17 // 16
    outs = tuple(np.empty(nbytes, dtype=np.uint8) for _ in range(CHIPS))
    return hs, layer, ids, tail, packed, outs, buf, kind


class Spinner:
    """Another Python thread that wants the GIL all the time."""

    def __enter__(self):
        self.stop = False

        def spin():
            n = 0
            while not self.stop:
                n += 1

        self.t = threading.Thread(target=spin, daemon=True)
        self.t.start()
        time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join()


def measure(fn):
    fn()
    walls, hs, gs = [], [], []
    for _ in range(REPS):
        time.sleep(GAP_S)
        t0 = time.perf_counter()
        t = fn()
        walls.append((time.perf_counter() - t0) * 1e3)
        hs.append(t["hash"])
        gs.append(t["lookup_pack"])
    w, h, g = statistics.median(walls), statistics.median(hs), statistics.median(gs)
    return w, h, g, w - h - g


def run(print_fn=print):
    hs, layer, ids, tail, packed, outs, buf, kind = inputs()
    q = CHUNK // CHIPS

    def single(th):
        _, t = cpp.fill_job(hs, layer, ids, tail, packed, outs, q, th, CHUNK, None)
        return t

    per = q // 32
    tiles = tuple(o[j * (o.size // per) : (j + 1) * (o.size // per)] for o in outs for j in range(per))
    assert len(tiles) * 32 == CHUNK

    def glued(k, th):
        n = CHUNK // k
        segs = []
        for j in range(k):  # (each segment its own tail, as the slots' tails; rows back to back)
            s = ids[j * n : (j + 1) * n].contiguous()
            segs.append((j * n, s, tail.clone().contiguous()))

        def job():
            agg = {"hash": 0.0, "lookup_pack": 0.0}
            for off, s, tl in segs:  # (tt/engram.py fill_tp_glued, the cpp branch)
                sub = tiles[off // 32 : (off + s.numel()) // 32]
                _, t = cpp.fill_job(hs, layer, s.contiguous(), tl, packed, sub, 32, th, s.numel(), None)
                cpp._OUTS.pop(id(sub), None)
                for a, x in t.items():
                    agg[a] += x
            return agg

        return job

    ptrs = cpp.tile_ptrs(tiles)

    def onecall(k, th):  # EH.1 ENGRAM_GLUED_ONECALL=on: the whole glued job in one C++ call (engram_host_cpp.glued_job)
        n = CHUNK // k
        segs = [(j * n, ids[j * n : (j + 1) * n].contiguous(), tail.clone().contiguous(), None, n) for j in range(k)]
        return lambda: cpp.glued_job(hs, layer, segs, CHUNK, packed, ptrs, th)

    print_fn(f"inputs: {kind}; table {packed.shape[0]} x 272 B; chunk {CHUNK}, {CHIPS} chips; median of {REPS}")
    if os.environ.get("BENCH_FRESH_ONLY"):
        fresh(hs, layer, packed, outs, tiles, print_fn, res := {})
        return res
    print_fn("case               threads   wall    hash  gather  python   (ms)")
    res = {}
    for th in THREADS:
        res[("single", th)] = measure(lambda: single(th))
        for k in SEGMENTS:
            res[(f"glued {k}x{CHUNK // k}", th)] = measure(glued(k, th))
            res[(f"onecall {k}x{CHUNK // k}", th)] = measure(onecall(k, th))
    names = ["single"] + [f"{w} {k}x{CHUNK // k}" for k in SEGMENTS for w in ("glued", "onecall")]
    for name in names:
        for th in THREADS:
            w, h, g, p = res[(name, th)]
            print_fn(f"{name:18s} {th:7d} {w:7.2f} {h:7.2f} {g:7.2f} {p:7.2f}")
    print_fn("\nwhile another Python thread spins (switch interval 5 ms), 24 threads:")
    with Spinner():
        for name, fn in (
            [("single", lambda: single(24))]
            + [(f"glued {k}x{CHUNK // k}", glued(k, 24)) for k in SEGMENTS]
            + [(f"onecall {k}x{CHUNK // k}", onecall(k, 24)) for k in SEGMENTS]
        ):
            w, h, g, p = measure(fn)
            res[(name, "spin")] = (w, h, g, p)
            print_fn(f"{name:18s} {'24':>7s} {w:7.2f} {h:7.2f} {g:7.2f} {p:7.2f}")
    fresh(hs, layer, packed, outs, tiles, print_fn, res)
    del packed, tiles, outs
    buf.close()
    return res


def fresh(hs, layer, packed, outs, tiles, print_fn, res):
    """Cold vs hot rows (module docstring, ``fresh``)."""
    try:
        from models.demos.common.bringup.core.spec import Spec
        from models.demos.common.bringup.reference.prompt import tokens
        from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import SPEC

        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
        allids = tokens(Spec.load(os.path.join(repo, SPEC)), (N_FRESH + 1) * CHUNK).reshape(-1).long()
        kind = "canonical prompt"
    except Exception as e:  # noqa: BLE001
        print_fn(f"fresh: prompt unavailable ({e!r}), random ids")
        allids = torch.randint(0, 129_280, ((N_FRESH + 1) * CHUNK,), generator=torch.Generator().manual_seed(1))
        kind = "random ids"
    q = CHUNK // CHIPS
    chunks = []
    for c in range(1, N_FRESH + 1):
        ids = allids[c * CHUNK : (c + 1) * CHUNK].contiguous()
        tail = hs.token_map[allids[c * CHUNK - 3 : c * CHUNK]].long().contiguous()
        h, _ = cpp.ngram_hashes(hs, ids, layer, tail, 16)
        u = torch.unique(h).numpy()
        packed[u] = np.random.default_rng(c).integers(0, 256, (u.size, 272), dtype=np.uint8)
        chunks.append((ids, tail, int(u.size)))

    def single(ids, tail):
        t0 = time.perf_counter()
        _, t = cpp.fill_job(hs, layer, ids, tail, packed, outs, q, 24, CHUNK, None)
        return (time.perf_counter() - t0) * 1e3, t["lookup_pack"]

    def glued4(ids, tail):
        t0 = time.perf_counter()
        g = 0.0
        n = CHUNK // 4
        for j in range(4):
            s = ids[j * n : (j + 1) * n].contiguous()
            sub = tiles[j * n // 32 : (j + 1) * n // 32]
            _, t = cpp.fill_job(hs, layer, s, tail, packed, sub, 32, 24, n, None)
            cpp._OUTS.pop(id(sub), None)
            g += t["lookup_pack"]
        return (time.perf_counter() - t0) * 1e3, g

    evict = np.zeros(1 << 30, dtype=np.uint8)
    print_fn(f"\nfresh vs hot rows ({kind}; {N_FRESH} chunks, unique rows a chunk {chunks[0][2]}), 24 threads:")
    for name, fn in (("single", single), ("glued 4x2048", glued4)):
        cold, hot = [], []
        for ids, tail, _ in chunks:
            evict[:] += 1  # (cold: 1 GiB through every cache level since this chunk was last read)
            time.sleep(GAP_S)
            cold.append(fn(ids, tail))
            time.sleep(GAP_S)
            hot.append(fn(ids, tail))
        # (each chunk's cold call follows the previous chunk's hot call: its own rows untouched since population)
        cw, cg = statistics.median(x[0] for x in cold), statistics.median(x[1] for x in cold)
        hw, hg = statistics.median(x[0] for x in hot), statistics.median(x[1] for x in hot)
        steady = []
        for _ in range(10):  # (HP.1's regime: the same chunk again and again)
            time.sleep(GAP_S)
            steady.append(fn(*chunks[0][:2]))
        sw, sg = statistics.median(x[0] for x in steady), statistics.median(x[1] for x in steady)
        res[(name, "fresh")] = (cw, cg, hw, hg, sw, sg)
        print_fn(
            f"{name:14s} cold wall {cw:5.2f} gather {cg:5.2f} | once more {hw:5.2f} / {hg:5.2f} | "
            f"steady (x10) {sw:5.2f} / {sg:5.2f}  (ms)"
        )


if __name__ == "__main__":
    run()
