"""256-row prefill matmuls (the 128-token TTFT path): where the 1D in0-multicast matmul loses against its floors.
Variants per shape (traced, µs per call): in0 in DRAM (as now) / in0 in L1 interleaved / in0 L1 width-sharded,
output in DRAM / L1, in0_block_w. Also the time of moving in0 DRAM -> L1. bfp8 weights, HiFi2, fp32 dest acc.
env: PM_SHAPES (gate,down,qkv_s,o_s), PM_M (256), PM_ITERS (20)
PM_MODE=mm: instead, minimal_matmul block configs (PM_CFGS "Mb:Kb:Nb:sh:sw,..." or a built-in small-M sweep) against
the served 1D path (in0 DRAM, out L1, bw8); shape "gu" = gate+up: served 1D gate (fused gelu) + 1D up + mul vs one
minimal_matmul on the tile-interleaved [gate|up] weight with fused GeGLU."""
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

SHAPES = {"gate": (3840, 7680), "down": (7680, 3840), "qkv_s": (3840, 4096), "o_s": (2048, 3840), "gu": (3840, 15360)}


def ck():
    return ttnn.init_device_compute_kernel_config(
        ttnn.device.Arch.BLACKHOLE,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def cfg_1d(grid, M, K, N, bw, cores=None, act=None):
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    cores = cores or grid.x * grid.y
    pn = -(-Nt // cores)
    while Nt % pn:
        pn += 1
    sw = max(w for w in range(1, 5) if pn % w == 0)
    sh = max(h for h in range(1, 5) if Mt % h == 0 and h * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=bw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=Mt,
        out_block_w=pn,
        per_core_M=Mt,
        per_core_N=pn,
        fuse_batch=True,
        fused_activation=act,
        mcast_in0=True,
    )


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
    return dt * 1e6


def mm_mode(mesh, grid, names, Ms, iters):
    rep = ttnn.ReplicateTensorToMesh(mesh)
    L1 = ttnn.L1_MEMORY_CONFIG
    gelu = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)  # as prefill.gelu_act
    if os.environ.get("PM_CFGS"):
        cfgs = [tuple(int(v) for v in c.split(":")) for c in os.environ["PM_CFGS"].split(",")]
    else:
        cfgs = []
        for mb in (1, 2, 4, 8):
            for nb in (2, 4, 8, 16):
                for kb in (4, 8, 16):
                    sh = max(h for h in (1, 2, 4) if mb % h == 0 and h <= 4)
                    sw = max(w for w in (1, 2, 4) if nb % w == 0 and sh * w <= 4)
                    cfgs.append((mb, kb, nb, sh, sw))
    for name in names:
        K, N = SHAPES[name]
        glu = name == "gu"
        wd = torch.randn(K, N) * 0.02
        w = ttnn.from_torch(wd, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        if glu:
            wg = ttnn.from_torch(
                wd[:, : N // 2], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            wu = ttnn.from_torch(
                wd[:, N // 2 :], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
        for M in Ms:
            x = ttnn.from_torch(
                torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            fl_d = K * N * 1088 / 1024 / 512e9 * 1e6
            fl_c = (M // 32) * (K // 32) * (N // 32) * 32 / (110 * 1.35e9) * 1e6
            print(f"{name} M={M} K={K} N={N}: floors DRAM {fl_d:.1f} FPU {fl_c:.1f} us", flush=True)
            if glu:
                Ng = N // 2

                def served():
                    g = ttnn.matmul(
                        x,
                        wg,
                        program_config=cfg_1d(grid, M, K, Ng, 8, act=gelu),
                        compute_kernel_config=ck(),
                        dtype=ttnn.bfloat16,
                        memory_config=L1,
                    )
                    u = ttnn.matmul(
                        x,
                        wu,
                        program_config=cfg_1d(grid, M, K, Ng, 8),
                        compute_kernel_config=ck(),
                        dtype=ttnn.bfloat16,
                        memory_config=L1,
                    )
                    m = ttnn.mul(g, u)
                    ttnn.deallocate(g)
                    ttnn.deallocate(u)
                    return m

            else:
                served = lambda: ttnn.matmul(
                    x,
                    w,
                    program_config=cfg_1d(grid, M, K, N, 8),
                    compute_kernel_config=ck(),
                    dtype=ttnn.bfloat16,
                    memory_config=L1,
                )  # noqa: E731
            t = traced(mesh, lambda: ttnn.deallocate(served()), iters)
            print(f"  {'served 1D (in0 DRAM, out L1, bw8)':34s} {t:8.1f} us", flush=True)
            kw = dict(fused_activation=gelu, fuse_swiglu=True) if glu else {}

            def mm(c, mc):
                extra = {}
                if c is not None:
                    mb, kb, nb, sh, sw = c
                    extra["config"] = ttnn.MinimalMatmulConfig(
                        M_block_size=mb,
                        K_block_size=kb,
                        N_block_size=nb,
                        subblock_h=sh,
                        subblock_w=sw,
                        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
                    )
                return ttnn.experimental.minimal_matmul(
                    x, w, compute_kernel_config=ck(), dtype=ttnn.bfloat16, memory_config=mc, **kw, **extra
                )

            res = []
            for c in [None] + cfgs:
                lab = "default" if c is None else ":".join(map(str, c))
                if c is not None and glu and c[2] % 2:
                    continue
                for mc, ml in ((ttnn.DRAM_MEMORY_CONFIG, "DRAM"), (L1, "L1")):
                    try:
                        t = traced(mesh, lambda: ttnn.deallocate(mm(c, mc)), iters)
                        res.append((t, lab, ml))
                        print(f"  minimal {lab:14s} out {ml:4s}    {t:8.1f} us", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"  minimal {lab:14s} out {ml:4s} failed: {str(e).splitlines()[0][:90]}", flush=True)
                        break
            for t, lab, ml in sorted(res)[:5]:
                print(f"  best: {lab} out {ml}: {t:.1f} us", flush=True)
            ttnn.deallocate(x)
        ttnn.deallocate(w)


def main():
    names = os.environ.get("PM_SHAPES", "gate,down,qkv_s,o_s").split(",")
    Ms = [int(x) for x in os.environ.get("PM_M", "256").split(",")]
    iters = int(os.environ.get("PM_ITERS", "20"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE)
    grid = mesh.compute_with_storage_grid_size()
    rep = ttnn.ReplicateTensorToMesh(mesh)
    L1 = ttnn.L1_MEMORY_CONFIG
    if os.environ.get("PM_MODE") == "mm":
        try:
            mm_mode(mesh, grid, names, Ms, iters)
        finally:
            ttnn.close_mesh_device(mesh)
        return
    try:
        for name in names:
            K, N = SHAPES[name]
            w = ttnn.from_torch(
                torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            for M in Ms:
                x = ttnn.from_torch(
                    torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
                )
                fl_d = K * N * 1088 / 1024 / 512e9 * 1e6
                fl_c = (M // 32) * (K // 32) * (N // 32) * 32 / (110 * 1.35e9) * 1e6
                print(f"{name} M={M} K={K} N={N}: floors DRAM {fl_d:.1f} FPU {fl_c:.1f} us", flush=True)
                ref = None

                def run(label, xin, pc, out_mc):
                    nonlocal ref
                    f = lambda: ttnn.matmul(
                        xin,
                        w,
                        program_config=pc,
                        compute_kernel_config=ck(),  # noqa: E731
                        dtype=ttnn.bfloat16,
                        memory_config=out_mc,
                    )
                    try:
                        y = f()
                        yt = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()
                        ttnn.deallocate(y)
                        d = 0.0 if ref is None else (yt - ref).abs().max().item()
                        ref = yt if ref is None else ref
                        t = traced(mesh, lambda: ttnn.deallocate(f()), iters)
                        print(f"  {label:40s} {t:8.1f} us  (diff {d:.3g})", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"  {label:40s} failed: {str(e).splitlines()[0][:110]}", flush=True)

                Kt = K // 32
                for bw in (8, 4, 12, 24):
                    if Kt % bw:
                        continue
                    run(f"in0 DRAM, out DRAM, bw{bw}", x, cfg_1d(grid, M, K, N, bw), ttnn.DRAM_MEMORY_CONFIG)
                xl = ttnn.to_memory_config(x, L1)
                t = traced(mesh, lambda: ttnn.deallocate(ttnn.to_memory_config(x, L1)), iters)
                print(f"  {'(move in0 DRAM -> L1 interleaved)':40s} {t:8.1f} us", flush=True)
                for bw in (8, 4):
                    run(f"in0 L1 interleaved, out DRAM, bw{bw}", xl, cfg_1d(grid, M, K, N, bw), ttnn.DRAM_MEMORY_CONFIG)
                run("in0 L1 interleaved, out L1, bw8", xl, cfg_1d(grid, M, K, N, 8), L1)
                run("in0 DRAM, out L1, bw8", x, cfg_1d(grid, M, K, N, 8), L1)
                # in0 width-sharded over K: one in0_block_w-wide shard per core on the first Kt/bw cores
                for bw in (2, 4):
                    nc = Kt // bw
                    if nc > grid.x * grid.y:
                        continue
                    cr = ttnn.num_cores_to_corerangeset(nc, grid, row_wise=True)
                    mc = ttnn.create_sharded_memory_config(
                        (M, bw * 32),
                        cr,
                        ttnn.ShardStrategy.WIDTH,
                        ttnn.ShardOrientation.ROW_MAJOR,
                        use_height_and_width_as_shard_shape=True,
                    )
                    try:
                        xs = ttnn.to_memory_config(x, mc)
                        t = traced(mesh, lambda: ttnn.deallocate(ttnn.to_memory_config(x, mc)), iters)
                        print(f"  {f'(move in0 DRAM -> L1 width-sharded {nc} cores)':40s} {t:8.1f} us", flush=True)
                        run(
                            f"in0 width-sharded {nc}c, out DRAM, bw{bw}",
                            xs,
                            cfg_1d(grid, M, K, N, bw),
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
                        ttnn.deallocate(xs)
                    except Exception as e:  # noqa: BLE001
                        print(f"  width-sharded {nc} cores failed: {str(e).splitlines()[0][:110]}", flush=True)
                ttnn.deallocate(xl)
                ttnn.deallocate(x)
            ttnn.deallocate(w)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
