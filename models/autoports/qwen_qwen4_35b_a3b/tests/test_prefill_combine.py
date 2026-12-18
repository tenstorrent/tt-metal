#!/usr/bin/env python3
"""tt/prefill_combine.py vs torch (exact fp32 expected up to summation order). Run through tools/devjob.sh."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)

from prefill_combine import PrefillCombine  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402


def main():
    md = open_q4_mesh()
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t, dt: ttnn.from_torch(
        t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG  # noqa
    )
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    K = 8
    P = PrefillCombine(md, K)
    ok = True
    try:
        for T in (200, 4096):
            Tp = -(-T // 32) * 32
            torch.manual_seed(T)
            g = (torch.randn(K, 1, Tp, 2048) * 3).bfloat16()
            w = torch.zeros(1, 1, Tp, 32)
            w[0, 0, :T, :K] = torch.rand(T, K)
            sh = torch.randn(1, 1, Tp, 2048)
            ref = sh[0, 0] + (g.float()[:, 0] * w[0, 0, :, :K].T[:, :, None]).sum(0)
            gd, wd, shd = up(g, ttnn.bfloat16), up(w, ttnn.float32), up(sh, ttnn.float32)
            for _ in range(3):
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                out = P.run(gd, wd, shd)
                ttnn.synchronize_device(md)
                dt = time.perf_counter() - t0
            o = host(out)[0, 0]
            err = float((o - ref).abs().max())
            good = err < 1e-4 * float(ref.abs().max())
            ok &= good
            print(
                f"T={T}: maxabs {err:.3e} (ref max {float(ref.abs().max()):.1f}) {dt * 1e3:.3f} ms "
                f"{'ok' if good else 'BAD'}",
                flush=True,
            )
        print("PASS" if ok else "FAIL", flush=True)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
