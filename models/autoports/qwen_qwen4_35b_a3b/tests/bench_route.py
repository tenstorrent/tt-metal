#!/usr/bin/env python3
"""Device time of the prefill MoE route layout (tt/prefill_route.py) and of the ids preparation before it
(typecast / to_layout / reshape of the top-k ids), random ids, per Tp. Synchronized, best of N. No weights.
Run through tools/devjob.sh: python -u tests/bench_route.py [--tp 128,4096]"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill_moe import MAXI, MT, NCORES  # noqa: E402
from prefill_route import PrefillRoute  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

E, K = 256, 8


def timeit(md, f, n=5):
    best = 1e9
    for _ in range(n):
        ttnn.synchronize_device(md)
        t = time.perf_counter()
        f()
        ttnn.synchronize_device(md)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", default="128,4096")
    a = ap.parse_args()
    md = open_q4_mesh()
    try:
        pr = PrefillRoute(md, E, K, NCORES, MAXI, MT)
        rep = ttnn.ReplicateTensorToMesh(md)
        for Tp in [int(x) for x in a.tp.split(",")]:
            R = (Tp * K + min(E, Tp * K) * 31 + 31) // 32 * 32
            torch.manual_seed(0)
            idx = torch.stack([torch.randperm(E)[:K] for _ in range(Tp)]).float().reshape(1, 1, Tp, K)
            idx_d = ttnn.from_torch(idx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)

            def prep():
                return ttnn.reshape(
                    ttnn.to_layout(ttnn.typecast(idx_d, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), [1, Tp * K]
                )

            ids = prep()
            pr.run(ids, Tp, R)
            t_prep = timeit(md, prep)
            t_run = timeit(md, lambda: pr.run(ids, Tp, R))
            print(f"[route] Tp={Tp} R={R}: ids prep {t_prep:.3f} ms, route program {t_run:.3f} ms", flush=True)
            i16 = ttnn.from_torch(
                idx.to(torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep
            )
            out_a = [ttnn.to_torch(ttnn.get_device_tensors(x)[0]) for x in pr.run(ids, Tp, R)]
            out_b = [ttnn.to_torch(ttnn.get_device_tensors(x)[0]) for x in pr.run(i16, Tp, R)]
            same = all(torch.equal(x, y) for x, y in zip(out_a, out_b))
            t_tile = timeit(md, lambda: pr.run(i16, Tp, R))
            print(
                f"[route] Tp={Tp}: route program from the uint16 tiles {t_tile:.3f} ms, outputs identical {same}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
