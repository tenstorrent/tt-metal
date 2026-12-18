"""Prefill norm + residual block (tt/fused/pnorm.py) vs fp32 torch and vs the stock op chain it replaces
(rms_norm + add + rms_norm / rms_norm + add + multiply); traced timing of both.

Usage: python tests/test_pnorm.py    env: PN_S ("256,512,1024,4096"), PN_TIME (traced iterations, default 20, 0 = skip),
       PN_PROF=1 (one extra eager call per case for the device profiler: run under python -m tracy)
"""
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused import pnorm as pn
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE, Gemma4Config


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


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
    cfg = Gemma4Config()
    H, eps = cfg.hidden, cfg.eps
    sizes = [int(s) for s in os.environ.get("PN_S", "256,512,1024,4096").split(",")]
    iters = int(os.environ.get("PN_TIME", "20"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
    ck = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    try:
        P = pn.PNorm(mesh, H, eps)
        print(
            f"grid {P.gx}x{P.gy}; layouts (RG, NG): " + ", ".join(f"S={S}: {P.layout(S // 32)}" for S in sizes),
            flush=True,
        )
        torch.manual_seed(3)
        g = (1.0 + 0.3 * torch.randn(H)).bfloat16()
        ls = 0.37
        dev = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        gam = dev(pn.gamma_tiles(g))
        g_rm = ttnn.from_torch(
            g.reshape(1, 1, -1, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep
        )
        fails = []
        for S in sizes:
            a = (torch.randn(1, 1, S, H) * 3.0).bfloat16()
            a[..., :5, :] *= 40.0  # a few large rows (attention sinks)
            x = (torch.randn(1, 1, S, H) * 8.0).bfloat16()
            a_d, x_d = dev(a), dev(x)
            back = lambda t: ttnn.to_torch(t, mesh_composer=comp)
            for mode in ("attn", "ff"):
                alloc = lambda: ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, S, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                o1 = alloc()
                o2 = alloc() if mode == "attn" else None
                fused = lambda: P(mode, a_d, x_d, gam, o1, o2, scalar=ls)
                fused()
                if os.environ.get("PN_PROF"):
                    ttnn.synchronize_device(mesh)
                    ttnn.ReadDeviceProfiler(mesh)
                    fused()
                    ttnn.synchronize_device(mesh)
                    ttnn.ReadDeviceProfiler(mesh)
                if mode == "attn":

                    def stock():
                        t = ttnn.rms_norm(a_d, epsilon=eps, weight=g_rm, compute_kernel_config=ck)
                        x2 = ttnn.add(x_d, t)
                        ttnn.deallocate(t)
                        h = ttnn.rms_norm(x2, epsilon=eps, compute_kernel_config=ck)
                        return x2, h

                    rx2, rh = pn.reference("attn", a, x, g, eps)
                    s2, sh = stock()
                    f2, fh = back(o1), back(o2)
                    s2, sh = back(s2), back(sh)
                    pairs = [("x2", f2, s2, rx2), ("h", fh, sh, rh)]
                else:

                    def stock():
                        t = ttnn.rms_norm(a_d, epsilon=eps, weight=g_rm, compute_kernel_config=ck)
                        x3 = ttnn.add(x_d, t)
                        ttnn.deallocate(t)
                        out = ttnn.multiply(x3, ls)
                        ttnn.deallocate(x3)
                        return (out,)

                    ro = pn.reference("ff", a, x, g, eps, ls)
                    pairs = [("out", back(o1), back(stock()[0]), ro)]
                for name, f, s, r in pairs:
                    f0, f1 = f[0].float(), f[1].float()
                    s0 = s[0].float()
                    r = r[0].float()
                    ef, es = (f0 - r).abs().max().item(), (s0 - r).abs().max().item()
                    mf, ms = (f0 - r).abs().mean().item(), (s0 - r).abs().mean().item()
                    bias = lambda t: ((t - r) * r.sign()).mean().item()  # < 0: magnitudes rounded down
                    print(
                        f"S={S} {mode} {name}: fused pcc {pcc(f0, r):.7f} max {ef:.4f} mean {mf:.5f} | "
                        f"stock pcc {pcc(s0, r):.7f} max {es:.4f} mean {ms:.5f} | bias fused {bias(f0):+.5f} stock {bias(s0):+.5f} | "
                        f"chips equal {torch.equal(f0, f1)}",
                        flush=True,
                    )
                    fails.append(None if torch.equal(f0, f1) else (S, mode, name, "chips differ"))
                    if not (pcc(f0, r) >= pcc(s0, r) - 1e-6 and mf <= ms * 1.05 + 1e-6):
                        fails.append((S, mode, name, mf, ms))
                if iters:

                    def stock_free():
                        for t in stock():
                            ttnn.deallocate(t)

                    tf = traced(mesh, fused, iters)
                    ts = traced(mesh, stock_free, iters)
                    print(f"  S={S} {mode}: fused {tf*1e6:.1f} us | stock {ts*1e6:.1f} us (traced)", flush=True)
                ttnn.deallocate(o1)
                if o2 is not None:
                    ttnn.deallocate(o2)
            ttnn.deallocate(a_d)
            ttnn.deallocate(x_d)
        fails = [f for f in fails if f]
        print("FAILS" if fails else "PASS", fails, flush=True)
        assert not fails, "fused less accurate than stock (or chips differ)"
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
