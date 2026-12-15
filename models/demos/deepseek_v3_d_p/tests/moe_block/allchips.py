"""Read 16 local worker counters during a traced forward and retain chip-specific profiler timestamps."""

import ctypes as ct
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import ttnn

clock = time.perf_counter_ns


class Monitor:
    def __init__(self, mesh):
        self.coord = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        path = next(
            p.split()[-1] for p in Path("/proc/self/maps").read_text().splitlines() if "/libtt_metal.so" in p
        )
        self.lib = ct.CDLL(path)
        self.read = getattr(self.lib, "_ZN2tt8tt_metal8internal16noc_read_reg_u32Ejjjm")
        with tempfile.TemporaryDirectory() as tmp:
            so = tmp + "/sweep.so"
            subprocess.run(
                [__import__("shutil").which("g++") or "clang++", "-O3", "-fPIC", "-shared", str(Path(os.environ["CLKTOOLS"]) / "sweep.cpp"), "-o", so],
                check=True,
            )
            self.native = ct.CDLL(so).sweep
        self.native.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_int,
            ct.c_uint64,
            ct.c_int,
        ]
        self.native.restype = ct.c_int

    def start(self, seconds, chips=16, parallel=2, period_ns=0):
        assert chips % parallel == 0
        k = chips // parallel
        cap = int(seconds * (1300000 if not period_ns else k * 1.5e9 / period_ns)) + 10000
        self.arrays = [np.empty((cap, 2), dtype=np.uint64) for i in range(parallel)]
        self.threads = []
        deadline = clock() + int(seconds * 1e9)

        def target(i):
            a = self.arrays[i]
            n = self.native(
                self.read, self.coord.x, self.coord.y, k * i, k, a.ctypes.data, len(a), deadline, period_ns
            )
            self.arrays[i] = a[:n].reshape(-1, k, 2)

        for i in range(parallel):
            thread = threading.Thread(target=target, args=(i,))
            thread.start()
            self.threads.append(thread)

    def finish(self):
        for th in self.threads:
            th.join()
        return {str(j): v for j, v in enumerate(z for a in self.arrays for z in a.transpose(1, 0, 2))}


def measure(mon, ct, mesh, step, avg, out):
    rec = []
    ops = {}
    sources = {}
    dropped = []

    def collect(batch):
        dropped.append(batch.dropped)
        for r in batch.records:
            ident = r.runtime_id
            if not ident:
                continue
            if ident not in ops:
                if step in (0, 101):
                    sources[ident] = [str(v) for v in r.kernel_sources]
                ops[ident] = next(
                    (k.split("/moe_block/")[1].split("/")[0] for k in r.kernel_sources if "/moe_block/" in k),
                    "other",
                )
            rec.append((r.chip_id, r.start_timestamp, r.end_timestamp, r.frequency, ident, ops[ident]))

    handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
    try:
        mon.start(0.025 + avg * 0.00125)
        time.sleep(0.002)
        before = clock()
        ct.replay(sync=False)
        ttnn.synchronize_device(mesh)
        after = clock()
        samples = mon.finish()
        time.sleep(0.35)
    finally:
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    print(
        "CHIPS",
        step,
        len(rec),
        sum(dropped),
        [len(samples[str(i)]) for i in [0, 8]],
        (after - before) / 1e6,
        avg,
        flush=True,
    )
    if sources:
        (out / f"sources{step}.json").write_text(json.dumps(sources))
    np.savez(out / f"all{step}.npz", **samples)
    (out / f"rec{step}.json").write_text(
        json.dumps(dict(before=before, after=after, rec=rec, dropped=sum(dropped)))
    )
