# t926 per-call A/B driver (from t873's test_t873_profile.py; never pushed). One block is one pytest session of one
# arm of the sparse ring SDPA's balance planning (ab926.sh sets the arm's env switch and its own kernel cache; the
# session checks the switch). One case: the Sol mask of step 5, layer 24 at the 10 s shape (T767_ROWS=9600 rows per
# device, T767_LOGICAL_N=73419 real tokens), LoFi, pooled K / V, K piece 256, as t873's `sparse:sol:s5l24`.
#   Timed:  P.traced_ms (one compile call, one trace capture, T926_REPS timed replays each followed by a sync).
#   Output: one more eager call, its output to host, sha256 of the torch tensor's bytes (all rows, and the first
#           LOGICAL_N rows) and its shape: the arms must give the same bytes.
#   Round 1: the size (text / data / bss) of the JIT-built sparse_ring_writer ELF found in the arm's kernel cache.
# Appends one JSON line to T926_OUT/results.jsonl: arm, round, ms (per call), mean_ms, median_ms, min_ms, load1,
# mem_free_gb, ts, the hashes, ... No profiler, no marks, no swap switch.
import glob
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa import test_sparse_ring_sdpa_perf as P
from tests.nightly.blackhole.sdpa.test_sparse_ring_sdpa import _density

runtime = P.runtime  # the module's mesh fixture
ROWS = int(os.environ.get("T767_ROWS", "9600"))
LOGICAL_N = int(os.environ.get("T767_LOGICAL_N", "73419"))
MASK = os.environ["T926_MASK"]
OUT = os.environ["T926_OUT"]
ARM, ROUND = os.environ["T926_ARM"], int(os.environ["T926_ROUND"])
K_CHUNK = 256
P.DENSE_CHUNKS.setdefault(ROWS, (320, 384) if ROWS <= 6144 else (256, 512))
P.REPS = int(os.environ.get("T926_REPS", "20"))
# the arm's switches as the factory reads them (set: PLAN_SERIAL by getenv != nullptr, STATIC_SLACK by atoi)
EXPECT = {
    "serial": {"TT_T926_PLAN_SERIAL": "1"},
    "group5": {},
    "group0": {"TT_T926_STATIC_SLACK": "0"},
    "group3": {"TT_T926_STATIC_SLACK": "3"},
    "group10": {"TT_T926_STATIC_SLACK": "10"},
}
SWITCHES = ("TT_T926_PLAN_SERIAL", "TT_T926_STATIC_SLACK")
sys.path.insert(0, os.environ["T926_AB"])
from fasth3_ab import host_state  # noqa: E402


def sol_mask(path, geo, S, H):
    """A #764 dump (bool [S, 14 heads of TP rank 0, nb, S * nb]) laid out as the op's [S, H, nb_pad, S * nb_pad]."""
    m = torch.from_numpy(np.load(path)["mask"].astype(np.int64))
    nb, nb_pad = geo.nb(), geo.nb_pad()
    assert m.shape[0] == S and m.shape[2] == nb and m.shape[3] == S * nb, (m.shape, S, nb)
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    reps = H // m.shape[1]
    mask.view(S, H, nb_pad, S, nb_pad)[:, :, :nb, :, :nb] = m.repeat(1, reps, 1, 1).view(S, H, nb, S, nb)
    return mask


def digest(t, logical_n):
    """sha256 of the tensor's bytes, head by head: of every row, and of the first `logical_n` rows of each head."""
    t3 = t.reshape(-1, t.shape[-2], t.shape[-1])
    full, logical = hashlib.sha256(), hashlib.sha256()
    for x in t3:
        b = x.contiguous().view(torch.uint8).numpy()
        full.update(b)
        logical.update(b[:logical_n])
    return full.hexdigest(), logical.hexdigest()


def output_check(mesh, case, fn):
    """One more call of the op; its output on host. Never fails the block: an error is recorded."""
    try:
        out = fn()
        ttnn.synchronize_device(mesh)
        if isinstance(out, (list, tuple)):
            out = out[0]
        t = ttnn.to_torch(out, mesh_composer=case.composer)
        P._free(out)
        full, logical = digest(t, LOGICAL_N)
        return {"out_sha256": full, "out_sha256_logical": logical, "out_shape": list(t.shape), "out_dtype": str(t.dtype)}
    except Exception as e:
        logger.error(f"[t926] output check failed: {e!r}"[:2000])
        return {"out_sha256": None, "out_err": repr(e)[:300]}


def elf_info():
    """The JIT-built sparse_ring_writer ELFs in this arm's kernel cache (newest 3): file bytes and, with a riscv
    `size` under the build's runtime/sfpi, text / data / bss. Best effort."""
    cache = os.environ.get("TT_METAL_CACHE", "")
    try:
        r = subprocess.run(
            ["find", cache, "-maxdepth", "12", "-name", "*.elf", "-path", "*sparse_ring_writer*", "-printf", "%T@ %s %p\n"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        rows = sorted((ln.split(" ", 2) for ln in r.stdout.splitlines() if ln.strip()), key=lambda x: -float(x[0]))
        tools = sorted(glob.glob(os.path.join(os.environ.get("TT_METAL_HOME", ""), "runtime/sfpi/compiler/bin/*-size")))
        out = {"elf_found": len(rows), "elf": []}
        for _, nbytes, path in rows[:3]:
            e = {"path": path.replace(cache, "<cache>"), "file_bytes": int(nbytes)}
            if tools:
                try:
                    s = subprocess.run([tools[0], path], capture_output=True, text=True, timeout=30)
                    cells = s.stdout.strip().splitlines()[1].split()
                    e.update(text=int(cells[0]), data=int(cells[1]), bss=int(cells[2]))
                except Exception as ex:
                    e["size_err"] = repr(ex)[:100]
            out["elf"].append(e)
        return out
    except Exception as e:
        return {"elf_err": repr(e)[:200]}


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: the fixture closes the mesh


def test_t926_percall(runtime):
    signal.signal(signal.SIGTERM, _term)
    want = EXPECT[ARM]
    got = {k: os.environ.get(k) for k in SWITCHES}
    assert got == {k: want.get(k) for k in SWITCHES}, f"arm {ARM} wants {want}, the process has {got}"
    t0 = time.time()
    mesh = runtime.mesh_device
    bench = P.Bench(runtime)
    try:
        case = bench.shape(ROWS, LOGICAL_N, lofi=True)
        mask = sol_mask(MASK, case.geo, case.S, case.H)
        density = round(_density(mask, case.geo, case.S), 4)
        t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        del mask
        try:
            fn = bench.sparse(t_mask, K_CHUNK, True)
            host = host_state()
            times = P.traced_ms(mesh, fn)
            check = output_check(mesh, case, fn)
        finally:
            ttnn.deallocate(t_mask)
    finally:
        bench._free()
    rec = {
        "arm": ARM,
        "round": ROUND,
        "ms": times,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "load1": host["load1"],
        "mem_free_gb": host["mem_free_gb"],
        "mem_avail_gb": host["mem_avail_gb"],
        "ts": time.strftime("%F %T", time.gmtime()) + " UTC",
        "reps": P.REPS,
        "rows": ROWS,
        "logical_n": LOGICAL_N,
        "density": density,
        "switches": {k: v for k, v in got.items() if v is not None},
        "pid": host["pid"],
        "job": os.environ.get("T926_JOB", ""),
        **check,
    }
    if ROUND == 1:
        rec.update(elf_info())
    rec["wall_s"] = round(time.time() - t0, 1)
    logger.info(f"[t926] {json.dumps({k: v for k, v in rec.items() if k != 'ms'})}")
    with open(os.path.join(OUT, "results.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
