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

K, N = (int(v) for v in os.environ.get("BENCH_SHAPE", "3072,4640").split(","))  # wo: 384,3072
FID = getattr(ttnn.MathFidelity, os.environ.get("BENCH_FID", "HiFi3"))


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


def pc2d(gx, gy, T, n_tiles, in0_block_w=4, sub_h=None, sub_w=None, obh=None, obw=None, pm=None):
    """2D multicast: M split over gy rows, N over gx columns; out_block_h / _w (obh, obw) block each core's output."""
    m_tiles = T // 32
    pm = pm or (m_tiles + gy - 1) // gy
    pn = (n_tiles + gx - 1) // gx
    bh, bw_ = obh or pm, obw or pn
    sw = sub_w or max(d for d in range(1, 5) if bw_ % d == 0)  # fp32 DST: subblock h * w <= 4
    sh = sub_h or max(d for d in range(1, 5) if bh % d == 0 and d * sw <= 4)
    kw = {} if obh is None and obw is None else dict(out_block_h=bh, out_block_w=bw_)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=in0_block_w, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, **kw)


RESERVED = {  # T: [(per_core_M, in0_block_w, out_block_h, out_block_w)]
    2048: [(7, 8, None, None), (7, 8, 7, 7), (7, 4, None, None), (8, 8, 4, None), (8, 8, 8, 7)],
    4096: [(13, 8, None, 7), (13, 4, None, 7), (14, 8, 7, None), (14, 8, 7, 7), (14, 8, 2, None), (16, 8, 4, None),
           (16, 8, 8, None), (16, 8, 8, 7)],
    8192: [(26, 8, 2, None), (26, 8, 13, 7), (26, 8, 13, None), (28, 8, 4, None), (28, 8, 7, None), (28, 8, 7, 7),
           (28, 8, 14, 7)],
}


def reserved(mesh, Ts):
    """BENCH_RESERVED=1: 11x10 2D configs (unpadded N) with the top 320 KB of every core's L1 occupied (doc/DESIGN.md
    L1 contract), HiFi3; a config whose CBs do not fit fails here as it would in serving."""
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
    res = reserve_decode_l1(mesh)  # noqa: F841
    rep = ttnn.ReplicateTensorToMesh(mesh)
    torch.manual_seed(0)
    w = (torch.randn(K, N) * K ** -0.5).bfloat16()
    wt = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    fid = FID
    for T in Ts:
        x = torch.randn(T, K).bfloat16()
        ref = x.double() @ w.double()
        xt = ttnn.from_torch(x.view(1, 1, T, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=rep)
        flops = 2 * T * K * N
        out, t = timeit(mesh, lambda: ttnn.linear(xt, wt, dtype=ttnn.bfloat16, compute_kernel_config=cfg(fid)))
        y = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double().view(T, N)
        ttnn.deallocate(out)
        print(f"[proj] reserved T={T} auto {t:6.3f} ms relerr {((y - ref).norm() / ref.norm()).item():.3e}", flush=True)
        if (K, N) == (3072, 4640):
            cands = RESERVED.get(T, [])
        else:  # generic: per_core_M from the grid rows (as is / even), output blocks of 2 / 4 rows or whole
            m = T // 32
            pm0 = -(-m // 10)
            kt = K // 32
            cands = []
            for bw in [d for d in (4, 6, 8, 12) if kt % d == 0]:
                cands += [(pm0, bw, None, None), (pm0 + pm0 % 2, bw, 2, None), (pm0 + (-pm0) % 4, bw, 4, None)]
        for pm, bw, obh, obw in cands:
            try:
                pc = pc2d(11, 10, T, N // 32, bw, obh=obh, obw=obw, pm=pm)
                out, t = timeit(mesh, lambda: ttnn.linear(xt, wt, dtype=ttnn.bfloat16,
                                                          compute_kernel_config=cfg(fid), program_config=pc))
                y = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double().view(T, N)
                err = ((y - ref).norm() / ref.norm()).item()
                print(f"[proj] reserved T={T} pm {pm} bw {bw} obh {obh} obw {obw}: {t:6.3f} ms "
                      f"({flops / t / 1e9:6.1f} TFLOP/s) relerr {err:.3e}", flush=True)
                ttnn.deallocate(out)
            except Exception as e:  # noqa: BLE001
                print(f"[proj] reserved T={T} pm {pm} bw {bw} obh {obh} obw {obw}: {str(e).splitlines()[0][:120]}",
                      flush=True)
        ttnn.deallocate(xt)


def blocked(mesh, Ts):
    """BENCH_BLOCKED=1: 11x10 2D configs with the unpadded weight (N = 145 tiles over 11 columns of 14) and output
    blocking, at HiFi3."""
    rep = ttnn.ReplicateTensorToMesh(mesh)
    torch.manual_seed(0)
    w = (torch.randn(K, N) * K ** -0.5).bfloat16()
    wt = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    fid = ttnn.MathFidelity.HiFi3
    for T in Ts:
        x = torch.randn(T, K).bfloat16()
        ref = x.double() @ w.double()
        xt = ttnn.from_torch(x.view(1, 1, T, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=rep)
        flops = 2 * T * K * N
        out, t = timeit(mesh, lambda: ttnn.linear(xt, wt, dtype=ttnn.bfloat16, compute_kernel_config=cfg(fid)))
        ttnn.deallocate(out)
        print(f"[proj] T={T} auto {t:6.3f} ms", flush=True)
        pm = (T // 32 + 9) // 10
        divs = [d for d in range(1, pm + 1) if pm % d == 0]
        cands = [(bw, obh, obw) for bw in (4, 8) for obh in [d for d in divs if d <= 8][-2:] + [None]
                 for obw in (7, None)]
        for bw, obh, obw in cands:
            try:
                pc = pc2d(11, 10, T, N // 32, bw, obh=obh, obw=obw)
                out, t = timeit(mesh, lambda: ttnn.linear(xt, wt, dtype=ttnn.bfloat16,
                                                          compute_kernel_config=cfg(fid), program_config=pc))
                y = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double().view(T, N)
                err = ((y - ref).norm() / ref.norm()).item()
                print(f"[proj] T={T} 2d pm {pm} bw {bw} obh {obh} obw {obw}: {t:6.3f} ms "
                      f"({flops / t / 1e9:6.1f} TFLOP/s) relerr {err:.3e}", flush=True)
                ttnn.deallocate(out)
            except Exception as e:  # noqa: BLE001
                print(f"[proj] T={T} 2d bw {bw} obh {obh} obw {obw}: {str(e).splitlines()[0][:140]}", flush=True)
        ttnn.deallocate(xt)


def main():
    Ts = [int(a) for a in sys.argv[1:]] or [2048, 8192]
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    g = mesh.compute_with_storage_grid_size()
    print(f"[proj] grid {g.x}x{g.y}", flush=True)
    if os.environ.get("BENCH_BLOCKED") or os.environ.get("BENCH_RESERVED"):
        try:
            (reserved if os.environ.get("BENCH_RESERVED") else blocked)(mesh, Ts)
        finally:
            ttnn.close_mesh_device(mesh)
        return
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
