"""Prefill timing at run-spec lengths (served chunking: 8192-token chunks), whole model, 1x4 mesh.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.bench_prefill 128,4096,32768
Random token ids (timing only). Each length runs once to compile, then timed; prints seconds, tokens/s, per-chunk
times and the FPU floor from tools/roofline.py.
"""
import os
import subprocess
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.model import NemoChonk

CHUNK = int(os.environ.get("NEMO_CHUNK", "8192"))


def floor(L):
    here = os.path.dirname(__file__)
    out = subprocess.run([sys.executable, os.path.join(here, "..", "tools", "roofline.py"), "prefill", "--len", str(L)],
                         capture_output=True, text=True).stdout.split("\n")[0]
    return out


def run(m, mesh, ids, pt):
    T = len(ids)
    times = []
    for s in range(0, T, CHUNK):
        e = min(T, s + CHUNK)
        t = time.time()
        h = m.prefill_row(ids[:e], s, 0, pt, want_hidden=(e == T))
        ttnn.synchronize_device(mesh)
        times.append(time.time() - t)
    return times


def main():
    lens = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "128,4096,32768").split(",")]
    mesh = open_mesh()
    try:
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=1)
        nb = (max(lens) + 127) // 128 + 1
        m.allocate_caches(num_kv_blocks=nb, block_size=128)
        if os.environ.get("NEMO_RESERVE", "1") == "1":
            # as served: the decode step's residents occupy the top 320 KB of every core (doc/DESIGN.md L1 contract)
            from ..tt.gdp.chunked import reserve_decode_l1

            _resv = reserve_decode_l1(mesh)  # noqa: F841 (kept alive for the whole bench)
            print("decode L1 reservation: on (NEMO_RESERVE=0 to measure without)", flush=True)
        pt = torch.arange(nb, dtype=torch.int32)
        g = torch.Generator().manual_seed(0)
        for L in lens:
            ids = torch.randint(1000, 200000, (L,), generator=g)
            with heartbeat(f"prefill {L} warm-up"):
                run(m, mesh, ids, pt)
            m.prof.clear()
            with heartbeat(f"prefill {L}"):
                ts = run(m, mesh, ids, pt)
            tot = sum(ts)
            if m.prof:
                print("RES breakdown (synchronized):", {k: round(v, 3) for k, v in sorted(m.prof.items(), key=lambda kv: -kv[1])}, flush=True)
                m.prof.clear()
            print(f"RES prefill L={L}: {tot:.3f} s ({L / tot:.0f} tok/s); chunks {[round(t, 3) for t in ts]} | "
                  f"{floor(L)}", flush=True)
        # NEMO_BREAKDOWN=L: one more L-token prefill with every part synchronized (NEMO_TRACE=2): seconds per part
        bl = int(os.environ.get("NEMO_BREAKDOWN", "0"))
        if bl:
            ids = torch.randint(1000, 200000, (bl,), generator=g)
            run(m, mesh, ids, pt)
            prev = os.environ.get("NEMO_TRACE")
            os.environ["NEMO_TRACE"] = "2"
            m.prof.clear()
            ts = run(m, mesh, ids, pt)
            os.environ.pop("NEMO_TRACE") if prev is None else os.environ.__setitem__("NEMO_TRACE", prev)
            print(f"RES breakdown L={bl} (synchronized per part, total {sum(ts):.3f} s):",
                  {k: round(v, 3) for k, v in sorted(m.prof.items(), key=lambda kv: -kv[1])}, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
