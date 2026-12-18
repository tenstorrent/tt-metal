"""Served-order prefill timing by prompt length: why a 2048-token served prompt took ~10 s TTFT after a same-shape
warm-up while 8192 took 0.84 s (served_fused3). Generator as served (caches, decode traces captured), then
prefill + 2 decode steps per case, timing TTFT and the program-cache entries each case adds (a compile shows as
new entries). Cases "a+b" are a prefill of a tokens then a continuation of b tokens (the prefix-cache split).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_lengths [cases...]"""
import os
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def entries(mesh):
    f = getattr(mesh, "num_program_cache_entries", None)
    return f() if f else -1


def main():
    cases = sys.argv[1:] or ["2048", "2047", "2049", "1500", "3000", "100", "8192", "1024+128", "2048+128",
                             "3072+300", "5120+640", "6144+2000"]
    mesh = open_mesh()
    try:
        with heartbeat("prefill_lengths"):
            g = NemoGenerator(mesh, max_batch=1, max_seq_len=65536)
            g.allocate_caches(320)
            g.prepare_traces()
            if os.environ.get("NEMOCHONK_WARM_PREFILL", "1") != "0":
                t = time.perf_counter()
                done = g.warm_prefill(8192, 320)
                print(f"RES warm_prefill {time.perf_counter() - t:.1f} s {done}", flush=True)
        pt = torch.arange(0, 320, dtype=torch.int32).reshape(1, -1)
        gen = torch.Generator().manual_seed(0)
        g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
        for c in cases:
            parts = [int(x) for x in c.split("+")]
            n = sum(parts)
            ids = torch.randint(1000, 100000, (1, n), generator=gen)
            e0 = entries(mesh)
            t0 = time.perf_counter()
            s = 0
            for j, p in enumerate(parts):
                last = j == len(parts) - 1
                g.prefill(ids, [s], [s + p], [0], pt, [last])
                s += p
            first = int(g.sample_prefill([0])[0])
            ttft = time.perf_counter() - t0
            e1 = entries(mesh)
            ids1 = torch.tensor([first], dtype=torch.int32)
            g.refresh_inputs(ids1, torch.tensor([n], dtype=torch.int32), pt[:, : g.W])
            t1 = time.perf_counter()
            for _ in range(2):
                g.decode(sample=True)
            ttnn.synchronize_device(mesh)
            print(f"RES case {c:>10} ttft {ttft:7.3f}s new_cache_entries {e1 - e0:5d} "
                  f"decode2 {(time.perf_counter() - t1) * 1e3:7.1f} ms entries_after_decode {entries(mesh) - e1}",
                  flush=True)
        print("RES stats", {k: v for k, v in g.stats.items() if "trace" in k}, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
