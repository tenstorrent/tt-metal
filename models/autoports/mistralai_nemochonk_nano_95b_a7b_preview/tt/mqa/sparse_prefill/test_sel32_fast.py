"""NEMOCHONK_SEL32_FAST (sel32.py) vs the reference SEL32 path (FAST=0): bit-identical sc32 and keep, and the time.
(1) crafted rows of every kind (test_sel32.crafted: causal tails, < 2048 finite, narrow bands -> rescans, ties, +-0,
    quantized, bf16-step straddles), R 64 at L 2080 / 4128 / 8192 / 65536: select(sc) both ways, digests on all chips.
(2) the served pass shapes from scores32 of e4m3-valued qI / kI (R 256 x L 131072, R 512 x L 65536, rows ~L - 7K):
    scores32 + select both ways: sc32 and keep digests, ms (median of 5, synchronized).
FAIL on any difference. The model-level check (y and caches) is test_st_cap with STCAP_AB=NEMOCHONK_SEL32_FAST=0,1.
Run (snapjob, a card lane): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_fast
"""
import hashlib
import os
import statistics
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32 import crafted, shard


def dg(t):
    return tuple(hashlib.sha1(ttnn.to_torch(x).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
                 for x in ttnn.get_device_tensors(t))


def setfast(v):
    os.environ["NEMOCHONK_SEL32_FAST"] = "1" if v else "0"


def main():
    mesh = CM.open_mesh()
    nd = mesh.shape[1]
    fails = []
    try:
        g = torch.Generator().manual_seed(3)
        for L in (2080, 4128, 8192, 65536):
            R = 64
            x = crafted(nd, R, L, g)
            sc = shard(mesh, x.reshape(nd, 1, R, L), ttnn.float32)
            d = {}
            for f in (0, 1):
                setfast(f)
                S.STATS = {}
                k = S.select(sc)
                d[f] = (dg(k), dict(S.STATS))
                S.STATS = None
                ttnn.deallocate(k)
            same = d[0][0] == d[1][0]
            print(f"RES crafted R {R} L {L}: keep FAST vs ref {'bit-equal' if same else 'DIFFERS'}; stats ref {d[0][1]} "
                  f"fast {d[1][1]}", flush=True)
            if not same or d[0][1] != d[1][1]:
                fails.append(f"crafted L {L}")
            ttnn.deallocate(sc)

        e4 = lambda t: t.to(torch.float8_e4m3fn).float()  # noqa: E731
        for R, L in ((256, 131072), (512, 65536)):
            first_pos = L - 8192 + 1024
            qI = ttnn.from_torch(e4(torch.randn(nd, 4, R, 128, generator=g) * 2), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            kI = ttnn.from_torch(e4(torch.randn(1, 1, L, 128, generator=g) * 2), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            wI32 = ttnn.from_torch(torch.randn(nd, 1, R, 32, generator=g) * 0.05, dtype=ttnn.float32,
                                   layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            d, ms = {}, {}
            for f in (0, 1):
                setfast(f)
                ts = []
                for it in range(6):
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    sc = S.scores32(qI, kI, wI32, first_pos)
                    k = S.select(sc)
                    ttnn.synchronize_device(mesh)
                    ts.append((time.perf_counter() - t0) * 1e3)
                    if it == 0:
                        d[f] = (dg(sc), dg(k))
                    ttnn.deallocate(sc)
                    ttnn.deallocate(k)
                ms[f] = statistics.median(ts[1:])
            same = d[0] == d[1]
            print(f"RES pass R {R} x L {L}: sc32 {'bit-equal' if d[0][0] == d[1][0] else 'DIFFERS'}, keep "
                  f"{'bit-equal' if d[0][1] == d[1][1] else 'DIFFERS'}; scores32 + select ref {ms[0]:.2f} ms, fast "
                  f"{ms[1]:.2f} ms ({ms[1] - ms[0]:+.2f} ms per pass)", flush=True)
            if not same:
                fails.append(f"pass R {R} L {L}")
            for t in (qI, kI, wI32):
                ttnn.deallocate(t)
    finally:
        os.environ.pop("NEMOCHONK_SEL32_FAST", None)
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
