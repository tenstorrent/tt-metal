"""MoE prefill ttnn matmuls under the decode L1 reservation (doc/DESIGN.md L1 contract): auto config vs explicit
program configs, per chip shapes at TP=4: gate [3072 -> 128] fp32 out, down [3072 -> 192], up [192 -> 3072],
shared w1 [3072 -> 256] fp32 out (bfp8), shared w2 [256 -> 3072] (bfp8).

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.bench_moe_mm [--T 8192] [--no-reserve]
"""
import argparse
import time

import torch
import ttnn

from ..tt.common import open_mesh, close_mesh, compute_cfg


def cfg2d(g, M, K, N, in0_bw, obh=None):
    """2D multicast: M over the grid rows, N over the columns."""
    gx, gy = g.x, g.y
    m, n = M // 32, N // 32
    pm = -(-m // gy)
    nx = min(gx, n)
    pn = -(-n // nx)
    if obh is None or obh >= pm:
        obh = pm
    else:
        pm = -(-pm // obh) * obh
    sw = max(d for d in range(1, 5) if pn % d == 0)
    sh = max(d for d in range(1, 5) if obh % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(nx, gy), in0_block_w=in0_bw, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, out_block_h=obh, out_block_w=pn)


def cfg1d(g, M, K, N, in0_bw, obh=None):
    """1D, M split over all cores (in1 multicast), the whole N per core."""
    ncores = g.x * g.y
    m, n = M // 32, N // 32
    pm = -(-m // ncores)
    if obh is None or obh >= pm:
        obh = pm
    else:
        pm = -(-pm // obh) * obh
    sw = max(d for d in range(1, 5) if n % d == 0)
    sh = max(d for d in range(1, 5) if obh % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=in0_bw, out_subblock_h=sh, out_subblock_w=sw,
        out_block_h=obh, out_block_w=n, per_core_M=pm, per_core_N=n, fuse_batch=True, fused_activation=None,
        mcast_in0=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--no-reserve", action="store_true")
    a = ap.parse_args()
    mesh = open_mesh()
    try:
        from ..tt.gdp.chunked import reserve_decode_l1

        res = None if a.no_reserve else reserve_decode_l1(mesh)
        g = mesh.compute_with_storage_grid_size()
        T = a.T
        rep = ttnn.ReplicateTensorToMesh(mesh)
        mk = lambda shape, dt: ttnn.from_torch(torch.randn(shape) * 0.05, dtype=dt, layout=ttnn.TILE_LAYOUT,  # noqa
                                              device=mesh, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        cases = [("gate", 3072, 128, ttnn.bfloat16, ttnn.float32), ("down", 3072, 192, ttnn.bfloat16, ttnn.bfloat16),
                 ("down32", 3072, 192, ttnn.bfloat16, ttnn.float32),
                 ("gate+down", 3072, 320, ttnn.bfloat16, ttnn.float32),
                 ("up", 192, 3072, ttnn.bfloat16, ttnn.bfloat16), ("s1", 3072, 256, ttnn.bfloat8_b, ttnn.float32),
                 ("s2", 256, 3072, ttnn.bfloat8_b, ttnn.bfloat16)]
        cc = compute_cfg("hifi4", packer_l1_acc=True)
        for name, K, N, wdt, odt in cases:
            x = mk([1, 1, T, K], ttnn.bfloat16)
            wt = mk([1, 1, K, N], wdt)
            variants = [("auto", None)]
            for bw in [b for b in (2, 3, 4, 6, 8) if (K // 32) % b == 0][-2:]:
                for obh in (None, 2, 4):
                    try:
                        variants.append((f"2d bw{bw} obh{obh}", cfg2d(g, T, K, N, bw, obh)))
                    except Exception:
                        pass
                    try:
                        variants.append((f"1d bw{bw} obh{obh}", cfg1d(g, T, K, N, bw, obh)))
                    except Exception:
                        pass
            for vn, pc in variants:
                try:
                    f = lambda: ttnn.linear(x, wt, dtype=odt, compute_kernel_config=cc, program_config=pc)  # noqa
                    ttnn.deallocate(f())
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    for _ in range(5):
                        ttnn.deallocate(f())
                    ttnn.synchronize_device(mesh)
                    print(f"RES T={T} {name} [{K}->{N}] {vn}: {(time.perf_counter() - t0) / 5 * 1e3:.3f} ms", flush=True)
                except Exception as e:  # noqa
                    print(f"RES T={T} {name} {vn}: failed ({str(e).splitlines()[0][:120]})", flush=True)
            ttnn.deallocate(x)
            ttnn.deallocate(wt)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
