"""Prefill matmul block-size sweep: minimal_matmul on the per-chip prefill shapes with explicit MinimalMatmulConfig vs
the op's default (8 x 8 x 8 blocks, 2 x 2 subblocks). Random bf16 activations, random bfp8 weights, the prefill compute
config (HiFi2, fp32 dest, packer L1 acc). Per config: device time per call (synchronized loop) and pcc vs the default.

usage: python probe_mm_cfg.py [shape ...]   shapes: qkv_s qkv_g o_s o_g geglu down (default all)
env: MMC_M (rows, default 4096), MMC_STAGE ("mn": M/N blocks at K 8 and 2x2 subblocks, then K and subblocks
     around the best; "list": only MMC_CFGS="Mb:Kb:Nb:sh:sw,...")
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tests.test_prefill import open_mesh
from models.autoports.google_gemma_4_12b_it.tt import prefill as P

SHAPES = {  # name: (K, N, fused GeGLU)
    "qkv_s": (3840, 4096, False),
    "qkv_g": (3840, 5120, False),
    "o_s": (2048, 3840, False),
    "o_g": (4096, 3840, False),
    "geglu": (3840, 15360, True),
    "down": (7680, 3840, False),
}


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main():
    names = sys.argv[1:] or list(SHAPES)
    M = int(os.environ.get("MMC_M", "4096"))
    stage = os.environ.get("MMC_STAGE", "mn")
    mesh = open_mesh()
    try:
        grid = mesh.compute_with_storage_grid_size()
        ck = P._ck(ttnn.MathFidelity.HiFi2, fp32=True, l1acc=True)
        gelu = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        torch.manual_seed(0)
        for name in names:
            K, N, glu = SHAPES[name]
            x = ttnn.from_torch(
                torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            w = ttnn.from_torch(
                torch.randn(1, 1, K, N) / K**0.5,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=rep,
            )
            kw = dict(fused_activation=gelu, fuse_swiglu=True) if glu else {}

            def run(cfg, reps=6):
                extra = {"config": cfg} if cfg is not None else {}
                o = ttnn.experimental.minimal_matmul(x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, **kw, **extra)
                ttnn.synchronize_device(mesh)
                t = time.perf_counter()
                for _ in range(reps):
                    ttnn.deallocate(o)
                    o = ttnn.experimental.minimal_matmul(
                        x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, **kw, **extra
                    )
                ttnn.synchronize_device(mesh)
                dt = (time.perf_counter() - t) / reps
                h = ttnn.to_torch(ttnn.get_device_tensors(o)[0]).float()
                ttnn.deallocate(o)
                return dt, h

            Nt = N // 32 // (2 if glu else 1)
            fpu = (M // 32) * (K // 32) * (N // 32) * 32 / (110 * 1.35e9)
            t0, ref = run(None)
            print(f"== {name} M={M} K={K} N={N}: default {t0*1e3:.3f} ms (FPU floor {fpu*1e3:.3f}, util {fpu/t0:.2f})")

            def mk(mb, kb, nb, sh, sw):
                return ttnn.MinimalMatmulConfig(
                    M_block_size=mb,
                    K_block_size=kb,
                    N_block_size=nb,
                    subblock_h=sh,
                    subblock_w=sw,
                    compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
                )

            res = {}

            def trial(c):
                if c in res:
                    return
                mb, kb, nb, sh, sw = c
                if mb % sh or nb % sw or (glu and nb % 2):
                    return
                try:
                    dt, h = run(mk(*c))
                    res[c] = dt
                    print(
                        f"   {mb:2d}:{kb:2d}:{nb:2d}:{sh}x{sw}  {dt*1e3:7.3f} ms  util {fpu/dt:.2f}  pcc vs default {pcc(h, ref):.6f}",
                        flush=True,
                    )
                except Exception as e:  # noqa: L1 / constraint failures
                    msg = str(e).split("\n")[0][:90]
                    print(f"   {mb:2d}:{kb:2d}:{nb:2d}:{sh}x{sw}  failed: {msg}", flush=True)

            if stage == "rounds":  # interleaved rounds (clock throttling moves single runs by ~10%): min / median
                cfgs = [None] + [tuple(int(v) for v in c.split(":")) for c in os.environ["MMC_CFGS"].split(",")]
                ts = {c: [] for c in cfgs}
                for _ in range(int(os.environ.get("MMC_ROUNDS", "4"))):
                    for c in cfgs:
                        try:
                            ts[c].append(run(None if c is None else mk(*c))[0])
                        except Exception as e:  # noqa
                            ts[c].append(float("nan"))
                for c in cfgs:
                    v = sorted(ts[c])
                    lab = "default" if c is None else ":".join(map(str, c))
                    print(
                        f"   {lab:14s} min {v[0]*1e3:7.3f}  median {v[len(v)//2]*1e3:7.3f} ms  util(min) {fpu/v[0]:.2f}",
                        flush=True,
                    )
                continue
            if stage == "list":
                for s in os.environ["MMC_CFGS"].split(","):
                    trial(tuple(int(v) for v in s.split(":")))
                continue
            for mb in (4, 8, 16):
                for nb in (4, 8, 16):
                    trial((mb, 8, nb, 2, 2))
            if not res:
                continue
            best = min(res, key=res.get)
            mb, _, nb, _, _ = best
            for kb in (4, 16, 32):
                trial((mb, kb, nb, 2, 2))
            best = min(res, key=res.get)
            mb, kb, nb, _, _ = best
            for sh, sw in ((1, 4), (4, 1), (1, 2), (2, 1)):
                trial((mb, kb, nb, sh, sw))
            best = min(res, key=res.get)
            print(
                f"   best {best}: {res[best]*1e3:.3f} ms vs default {t0*1e3:.3f} ({(t0-res[best])*1e3:+.3f} ms saved)"
            )
            ttnn.deallocate(x)
            ttnn.deallocate(w)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
