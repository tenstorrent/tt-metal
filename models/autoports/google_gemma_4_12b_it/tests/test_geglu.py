"""Prefill gate/up: minimal_matmul with fused GeGLU (fuse_swiglu + GELU_TANH, one [K, 2N] tile-pair-interleaved
weight) vs the current path (gate matmul with fused gelu, up matmul, multiply; 1D matmuls up to MM1D_MAX_M rows), both
against an fp32 torch GeGLU on the same (bfp8-rounded) weights; traced timing.

Usage: python tests/test_geglu.py    env: GG_S ("256,512,1024,4096"), GG_TIME (traced iterations, default 10)
"""
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import prefill as P
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

K, N = 3840, 7680  # hidden, intermediate per chip


def interleave(wg, wu):
    """[K, N] gate and up -> [K, 2N] with column tile 2p = gate tile p, 2p+1 = up tile p."""
    k, n = wg.shape
    return torch.stack([wg.reshape(k, n // 32, 32), wu.reshape(k, n // 32, 32)], 2).reshape(k, 2 * n)


def traced(mesh, fn, iters):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(iters):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / iters
    ttnn.release_trace(mesh, tid)
    return dt


def main():
    sizes = [int(s) for s in os.environ.get("GG_S", "256,512,1024,4096").split(",")]
    iters = int(os.environ.get("GG_TIME", "10"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    first = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])
    fails = []
    try:
        pm = P.PrefillModel.__new__(P.PrefillModel)  # only _mm / _cfg_1d and their settings
        pm.mesh = mesh
        pm.mm_ck = P._ck(ttnn.MathFidelity.HiFi2, fp32=True, l1acc=True)
        act = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)
        torch.manual_seed(3)
        wg = torch.randn(K, N) * 0.02
        wu = torch.randn(K, N) * 0.02
        dev_w = lambda w: ttnn.from_torch(
            w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
        )
        wg_d, wu_d = dev_w(wg), dev_w(wu)
        wgu_d = dev_w(interleave(wg, wu))
        wg_q, wu_q = first(wg_d).float().reshape(K, N), first(wu_d).float().reshape(K, N)
        for S in sizes:
            h = torch.randn(S, K).bfloat16()
            h_d = ttnn.from_torch(
                h[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            hf = h.float()
            ref = torch.nn.functional.gelu(hf @ wg_q, approximate="tanh") * (hf @ wu_q)

            def stock():
                g = pm._mm(h_d, wg_d, act)
                u = pm._mm(h_d, wu_d)
                m = ttnn.mul(g, u)
                ttnn.deallocate(g)
                ttnn.deallocate(u)
                return m

            def fused():
                return ttnn.experimental.minimal_matmul(
                    h_d,
                    wgu_d,
                    fused_activation=act,
                    fuse_swiglu=True,
                    compute_kernel_config=pm.mm_ck,
                    dtype=ttnn.bfloat16,
                )

            res = {}
            for name, fn in (("stock", stock), ("fused", fused)):
                o = fn()
                t = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
                ttnn.deallocate(o)
                a, b = t[0].float().reshape(S, N), t[1].float().reshape(S, N)
                err = (a - ref).abs()
                res[name] = err.mean().item()
                rel = err.mean().item() / ref.abs().mean().item()
                print(
                    f"S={S} {name}: mean err {err.mean():.3e} (rel {rel:.3e}) max {err.max():.3e} "
                    f"bias {(a - ref).mean():.2e} chips equal {torch.equal(a, b)}",
                    flush=True,
                )
            if res["fused"] > res["stock"] * 1.05:
                fails.append((S, res))
            if os.environ.get("GG_SWEEP") == "1":  # fused GeGLU over block / subblock / grid configs
                g = mesh.compute_with_storage_grid_size()
                for mb, kb, nb, sh, sw, gx, gy in [
                    (8, 8, 8, 2, 2, g.x, g.y),
                    (4, 8, 8, 2, 2, g.x, g.y),
                    (2, 8, 8, 2, 2, g.x, g.y),
                    (1, 8, 8, 1, 4, g.x, g.y),
                    (2, 8, 8, 1, 4, g.x, g.y),
                    (8, 8, 4, 2, 2, g.x, g.y),
                    (8, 4, 8, 2, 2, g.x, g.y),
                    (8, 12, 4, 2, 2, g.x, g.y),
                    (4, 12, 4, 2, 2, g.x, g.y),
                    (8, 8, 8, 4, 2, g.x, g.y),
                    (8, 8, 2, 2, 2, g.x, g.y),
                    (1, 12, 4, 1, 4, g.x, g.y),
                    (8, 8, 8, 2, 2, g.y, g.x),
                    (8, 8, 4, 2, 2, g.x, 8),
                    (4, 8, 4, 2, 2, g.x, 8),
                    (2, 8, 8, 2, 2, 8, g.y),
                ]:
                    cfg = ttnn.MinimalMatmulConfig(
                        M_block_size=mb,
                        K_block_size=kb,
                        N_block_size=nb,
                        subblock_h=sh,
                        subblock_w=sw,
                        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                    )
                    fn = lambda: ttnn.deallocate(
                        ttnn.experimental.minimal_matmul(
                            h_d,
                            wgu_d,
                            fused_activation=act,
                            fuse_swiglu=True,
                            compute_kernel_config=pm.mm_ck,
                            dtype=ttnn.bfloat16,
                            config=cfg,
                        )
                    )
                    try:
                        t = traced(mesh, fn, iters)
                        print(f"  sweep S={S} M{mb} K{kb} N{nb} sb{sh}x{sw} grid {gx}x{gy}: {t*1e6:.1f} us", flush=True)
                    except Exception as e:  # noqa
                        print(f"  sweep S={S} M{mb} K{kb} N{nb} sb{sh}x{sw} grid {gx}x{gy}: failed {str(e)[:120]}")
            if iters:

                def free(fn):
                    return lambda: ttnn.deallocate(fn())

                ts = traced(mesh, free(stock), iters)
                tf = traced(mesh, free(fused), iters)
                print(f"  S={S}: fused {tf*1e6:.1f} us | stock {ts*1e6:.1f} us (traced)", flush=True)
            ttnn.deallocate(h_d)
        print("FAILS" if fails else "PASS", fails, flush=True)
        assert not fails
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
