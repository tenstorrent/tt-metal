"""TTFT with decode buckets on vs off (decode_buckets6: 1.82 s / 5.71 s with NEMOCHONK_DECODE_BUCKETS=1,16 vs
0.23 s / 0.13 s with one bucket, test_generator_trace 16). Generator in test_generator_trace's order (B=16, caches,
decode traces), then prefill calls timed per part (prefill synced, first-token sample), with the program-cache
entries each call adds and the trace recaptures of the decode that follows; one call under cProfile (host time per
Python call; time inside ttnn/C++ calls vs pure Python) and one under NEMO_TRACE=2 (synchronized device time per
prefill part). Mode "sync": a ttnn.synchronize_device just before the prefill, timed (host blocked on device work
still draining, e.g. the non-blocking decode traces, shows there instead of in the prefill enqueue).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.ttft_buckets [B]"""
import cProfile
import io
import os
import pstats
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
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    mesh = open_mesh()
    try:
        with heartbeat("ttft_buckets"):
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=65536)
            g.allocate_caches(256)
            g.prepare_traces()
        print(f"RES buckets {g.buckets} env {os.environ.get('NEMOCHONK_DECODE_BUCKETS')!r}", flush=True)
        pt = torch.arange(0, 64, dtype=torch.int32).reshape(1, -1)
        gen = torch.Generator().manual_seed(0)
        g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
        plan = [(21, 4, ""), (127, 4, ""), (21, 4, "sync"), (127, 4, "sync"), (127, 4, ""), (127, 0, ""),
                (127, 0, "sync"), (127, 4, "prof"), (127, 4, "trace")]
        for k, (n, steps, mode) in enumerate(plan):
            ids = torch.randint(1000, 100000, (1, n), generator=gen)
            st0 = dict(g.stats)
            e0 = entries(mesh)
            pr = cProfile.Profile() if mode == "prof" else None
            if mode == "trace":
                os.environ["NEMO_TRACE"] = "2"
                g.model.prof.clear()
            presync = -1.0
            if mode == "sync":
                ts = time.perf_counter()
                ttnn.synchronize_device(mesh)
                presync = time.perf_counter() - ts
            t0 = time.perf_counter()
            if pr:
                pr.enable()
            g.prefill(ids, [0], [n], [0], pt, [True])
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
            first = int(g.sample_prefill([0])[0])
            t3 = time.perf_counter()
            if pr:
                pr.disable()
            os.environ["NEMO_TRACE"] = "0"
            e1 = entries(mesh)
            ids1 = torch.zeros(B, dtype=torch.int32)
            ids1[0] = first
            pos = torch.full((B,), -1, dtype=torch.int32)
            pos[0] = n
            table = torch.zeros(B, pt.shape[1], dtype=torch.int32)
            table[0] = pt[0]
            g.refresh_inputs(ids1, pos, table)
            t4 = time.perf_counter()
            for _ in range(steps):
                g.decode(sample=True)
            ttnn.synchronize_device(mesh)
            t5 = time.perf_counter()
            d = {key: g.stats[key] - st0.get(key, 0) for key in ("trace_recaptures", "trace_recapture_ms")}
            print(f"RES call {k} len {n:4d} {mode:5s} ttft {t3 - t0:7.3f}s (prefill enqueue {t1 - t0:6.3f} sync "
                  f"{t2 - t1:6.3f} sample {t3 - t2:6.3f}) new_cache_entries {e1 - e0:4d} | decode {steps} steps "
                  f"{(t5 - t4) * 1e3:7.1f} ms bucket {g.bucket} entries {entries(mesh) - e1} recaptures "
                  f"{d['trace_recaptures']} ({d['trace_recapture_ms']} ms) presync {presync:.3f}s", flush=True)
            if pr:
                ps = pstats.Stats(pr)
                native = sum(v[2] for k, v in ps.stats.items() if k[0] == "~")  # builtins / C++ bindings (ttnn)
                total = sum(v[2] for v in ps.stats.values())
                print(f"RES cprofile tottime {total:.3f}s: inside native calls (ttnn/C++/builtins) {native:.3f}s, "
                      f"pure Python {total - native:.3f}s", flush=True)
                s = io.StringIO()
                pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
                print("RES cprofile cumulative\n" + s.getvalue(), flush=True)
                s = io.StringIO()
                pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(15)
                print("RES cprofile tottime\n" + s.getvalue(), flush=True)
            if mode == "trace":
                parts = {key: round(v, 3) for key, v in sorted(g.model.prof.items(), key=lambda kv: -kv[1])}
                print(f"RES NEMO_TRACE=2 parts (s, synchronized) {parts}", flush=True)
        print("RES stats", dict(g.stats), flush=True)
        print("RES ttft_buckets done", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
