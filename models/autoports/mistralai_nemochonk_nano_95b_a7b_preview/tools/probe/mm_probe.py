import sys, torch, ttnn
from common import *

SHAPES = [(3072, 4608), (1536, 3072), (3072, 1024), (1024, 768)]
DT = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}
BYTES = {"bf8": 1088/1024, "bf4": 576/1024, "bf16": 2.0}  # per element

def run(mesh, K, N, dtn, mode, cores=None, readers=1):
    dt = DT[dtn]
    fid = ttnn.MathFidelity.LoFi if dtn == "bf4" else ttnn.MathFidelity.HiFi2
    ck = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True) \
        if False else ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=fid, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True)
    w = torch.randn(K, N)
    banks = mesh.dram_grid_size().x
    mapper = ttnn.ReplicateTensorToMesh(mesh)
    if mode == "dram_sharded":
        pad = ((N + 32 * banks * readers - 1) // (32 * banks * readers)) * 32 * banks * readers
        w = torch.nn.functional.pad(w, (0, pad - N))
        dg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
        wm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                               ttnn.ShardSpec(dg, [K, pad // banks], ttnn.ShardOrientation.ROW_MAJOR))
        wt = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
        wt = ttnn.to_device(wt, mesh, memory_config=wm)
        grid = mesh.compute_with_storage_grid_size()
        in_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(cores, grid, True), [32, K // cores], ttnn.ShardOrientation.ROW_MAJOR))
        x = ttnn.from_torch(torch.randn(1, 1, 32, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
        x = ttnn.to_device(x, mesh, memory_config=in_mem)
        kt = K // 32 // cores
        blk = max(b for b in range(1, kt + 1) if kt % b == 0 and b <= 16)
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=blk, per_core_M=1, per_core_N=(pad // 32 + cores - 1) // cores, num_workers_per_dram_bank=readers)
        fn = lambda: ttnn.linear(x, wt, dtype=ttnn.bfloat16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                                 program_config=pc, compute_kernel_config=ck)
        nbytes = K * pad * BYTES[dtn]
    else:
        wt = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
        wt = ttnn.to_device(wt, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        x = ttnn.from_torch(torch.randn(1, 1, 32, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
        x = ttnn.to_device(x, mesh, memory_config=ttnn.L1_MEMORY_CONFIG)
        fn = lambda: ttnn.linear(x, wt, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=ck)
        nbytes = K * N * BYTES[dtn]
    us = time_trace(mesh, fn)
    return us, nbytes, us

def main():
    mesh = open_mesh((1, 4))
    try:
        print("dram grid", mesh.dram_grid_size(), "compute grid", mesh.compute_with_storage_grid_size(), flush=True)
        for (K, N) in SHAPES:
            for dtn in ("bf8", "bf4", "bf16"):
                cfgs = [("interleaved", None, 1)]
                kt = K // 32
                for c in (8, 12, 16, 24, 32, 48, 96):
                    if kt % c == 0 and (K // c) % 32 == 0:
                        for r in (1, 2):
                            cfgs.append(("dram_sharded", c, r))
                for mode, c, r in cfgs:
                    try:
                        us, nb, _ = run(mesh, K, N, dtn, mode, c, r)
                        print(f"RES K={K} N={N} {dtn} {mode} cores={c} readers={r} us={us:.2f} GBps={nb/us/1e3:.1f} wbytes={nb/1e6:.2f}MB", flush=True)
                    except Exception as e:
                        print(f"ERR K={K} N={N} {dtn} {mode} cores={c} readers={r}: {str(e)[:150]!r}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
main()
