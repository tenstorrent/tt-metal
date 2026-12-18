"""GDP prefill input projection per chip: h [T, 3072] bf16 x W [3072, 4640] -> [T, 4640] bf16. Times ttnn.linear at
HiFi4 / HiFi3 / HiFi2 with bf16 and bfp8 weights and a few explicit 2D-multicast program configs (N padded to a
multiple of the grid width where needed), and reports each output's error vs the fp64 product of the same bf16
inputs (relerr = |y - ref| / |ref| over the whole tensor). python bench_gdp_proj.py [T ...]"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

K, N = 3072, 4640


def timeit(mesh, fn, n=5):
    out = fn()
    ttnn.synchronize_device(mesh)
    t0 = time.time()
    for _ in range(n):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh)
    return out, 1e3 * (time.time() - t0) / n


def cfg(fid):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                           packer_l1_acc=True)


def pc2d(gx, gy, T, n_tiles, in0_block_w=4, sub_h=None, sub_w=None):
    """2D multicast: M split over gy rows, N over gx columns."""
    m_tiles = T // 32
    pm = (m_tiles + gy - 1) // gy
    pn = (n_tiles + gx - 1) // gx
    sw = sub_w or max(d for d in range(1, 5) if pn % d == 0)  # fp32 DST: subblock h * w <= 4
    sh = sub_h or max(d for d in range(1, 5) if pm % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=in0_block_w, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None)


def main():
    Ts = [int(a) for a in sys.argv[1:]] or [2048, 8192]
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    g = mesh.compute_with_storage_grid_size()
    print(f"[proj] grid {g.x}x{g.y}", flush=True)
    torch.manual_seed(0)
    w = (torch.randn(K, N) * K ** -0.5).bfloat16()
    wpad = {}
    try:
        for T in Ts:
            x = torch.randn(T, K).bfloat16()
            ref = x.double() @ w.double()
            xt = ttnn.from_torch(x.view(1, 1, T, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=rep)
            flops = 2 * T * K * N
            wsets = (("bf16", ttnn.bfloat16),) if os.environ.get("BENCH_BF16_ONLY") else (
                ("bf16", ttnn.bfloat16), ("bfp8", ttnn.bfloat8_b))
            fids = (ttnn.MathFidelity.HiFi3,) if os.environ.get("BENCH_BF16_ONLY") else (
                ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi)
            for wname, wdt in wsets:
                wt = ttnn.from_torch(w, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
                for fid in fids:
                    out, t = timeit(mesh, lambda: ttnn.linear(xt, wt, dtype=ttnn.bfloat16,
                                                              compute_kernel_config=cfg(fid)))
                    y = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double().view(T, N)
                    err = ((y - ref).norm() / ref.norm()).item()
                    print(f"[proj] T={T} w {wname} {str(fid).split('.')[-1]:5s} auto   {t:6.3f} ms "
                          f"({flops / t / 1e9:6.1f} TFLOP/s) relerr {err:.3e}", flush=True)
                    ttnn.deallocate(out)
                # explicit 2D configs at HiFi2 / HiFi4: N padded to gx * per_core_N tiles
                for gx, gy, bw in ((g.x, g.y, 2), (g.x, g.y, 4), (g.x, g.y, 8), (10, g.y, 4), (10, g.y, 8),
                                   (g.x, 8, 4), (10, 8, 4)):
                    pn = (N // 32 + gx - 1) // gx
                    npad = gx * pn * 32
                    key = (wname, npad)
                    if key not in wpad:
                        wp = torch.zeros(K, npad, dtype=torch.bfloat16)
                        wp[:, :N] = w
                        wpad[key] = ttnn.from_torch(wp, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=mesh,
                                                    mesh_mapper=rep)
                    for fid in fids:
                        try:
                            pc = pc2d(gx, gy, T, npad // 32, bw)
                            out, t = timeit(mesh, lambda: ttnn.linear(xt, wpad[key], dtype=ttnn.bfloat16,
                                                                      compute_kernel_config=cfg(fid),
                                                                      program_config=pc))
                            y = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double().view(T, npad)[:, :N]
                            err = ((y - ref).norm() / ref.norm()).item()
                            print(f"[proj] T={T} w {wname} {str(fid).split('.')[-1]:5s} 2d {gx}x{gy} pn {pn} "
                                  f"bw {bw} {t:6.3f} ms ({flops / t / 1e9:6.1f} TFLOP/s) relerr {err:.3e}",
                                  flush=True)
                            ttnn.deallocate(out)
                        except Exception as e:  # noqa: BLE001
                            print(f"[proj] T={T} w {wname} 2d {gx}x{gy} bw {bw}: {str(e).splitlines()[0][:150]}",
                                  flush=True)
                ttnn.deallocate(wt)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
